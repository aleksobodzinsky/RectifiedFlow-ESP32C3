

#include <Arduino.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "mbedtls/base64.h"

#include "model.h"

const int COND_DIM = 32;
constexpr float Q_ONE = 512.0f;  // Q7.9 fixed-point
constexpr float INV_Q_ONE = 1.0f / 512.0f;

// Gaussian RNG 
uint32_t rng_state = 1337;
float rand_uniform() {
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 17;
  rng_state ^= rng_state << 5;
  return (rng_state >> 8) / 16777216.0f;
}

float rand_randn() {
  float u1 = rand_uniform();
  float u2 = rand_uniform();
  if (u1 < 1e-7f) u1 = 1e-7f;
  return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

inline int16_t clamp_q16(int32_t v) {
  if (v > 32767) return 32767;
  if (v < -32768) return -32768;
  return (int16_t)v;
}

inline int16_t silu_q9(int16_t x_q) {
  if (x_q <= -4096) return 0;
  if (x_q >= 4096) return x_q;
  float xf = (float)x_q * INV_Q_ONE;
  float yf = xf / (1.0f + expf(-xf));
  return clamp_q16((int32_t)roundf(yf * Q_ONE));
}

// --- 100% SRAM Weight Cache ---
int8_t* sram_weights = NULL;
size_t sram_weight_bytes = 0;

inline const int8_t* get_layer_w(int layer_idx) {
  int32_t off = rf_w_offsets[layer_idx];
  if (sram_weights && (size_t)off < sram_weight_bytes) return sram_weights + off;
  return rf_weights + off;
}

void linear_q9(int16_t* out_q, const int16_t* in_q, int in_dim, int out_dim, int layer_idx) {
  const int8_t* w = get_layer_w(layer_idx);
  const float* b = rf_biases + rf_b_offsets[layer_idx];
  const int32_t scale_q16 = (int32_t)roundf(rf_w_scales[layer_idx] * 65536.0f);

  for (int o = 0; o < out_dim; o++) {
    int32_t acc = 0;
    const int8_t* w_row = w + o * in_dim;
    for (int i = 0; i < in_dim; i++) acc += (int32_t)w_row[i] * (int32_t)in_q[i];
    int32_t scaled = (int32_t)(((int64_t)acc * scale_q16) >> 16);
    int32_t bias_q = (int32_t)roundf(b[o] * Q_ONE);
    out_q[o] = clamp_q16(scaled + bias_q);
  }
}

void conv2d_3x3_q9(int16_t* out_q, const int16_t* in_q, int H, int W, int in_c, int out_c, int layer_idx) {
  const int8_t* w = get_layer_w(layer_idx);
  const float* b = rf_biases + rf_b_offsets[layer_idx];
  const int32_t scale_q16 = (int32_t)roundf(rf_w_scales[layer_idx] * 65536.0f);
  const int hw = H * W;
  static int32_t acc_plane[24 * 24];

  for (int oc = 0; oc < out_c; oc++) {
    memset(acc_plane, 0, hw * sizeof(int32_t));
    for (int ic = 0; ic < in_c; ic++) {
      const int16_t* in_plane = in_q + ic * hw;
      const int8_t* k = w + ((oc * in_c + ic) * 9);
      int32_t k0 = k[0], k1 = k[1], k2 = k[2];
      int32_t k3 = k[3], k4 = k[4], k5 = k[5];
      int32_t k6 = k[6], k7 = k[7], k8 = k[8];

      for (int y = 1; y < H - 1; y++) {
        const int16_t* r0 = in_plane + (y - 1) * W;
        const int16_t* r1 = in_plane + y * W;
        const int16_t* r2 = in_plane + (y + 1) * W;
        int32_t* op = acc_plane + y * W;
        for (int x = 1; x < W - 1; x++) {
          op[x] += r0[x - 1] * k0 + r0[x] * k1 + r0[x + 1] * k2
                   + r1[x - 1] * k3 + r1[x] * k4 + r1[x + 1] * k5
                   + r2[x - 1] * k6 + r2[x] * k7 + r2[x + 1] * k8;
        }
      }

      for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
          if (y > 0 && y < H - 1 && x > 0 && x < W - 1) continue;
          int32_t acc = 0;
          for (int ky = -1; ky <= 1; ky++) {
            int iy = y + ky;
            if (iy < 0 || iy >= H) continue;
            for (int kx = -1; kx <= 1; kx++) {
              int ix = x + kx;
              if (ix < 0 || ix >= W) continue;
              acc += (int32_t)k[(ky + 1) * 3 + (kx + 1)] * (int32_t)in_plane[iy * W + ix];
            }
          }
          acc_plane[y * W + x] += acc;
        }
      }
    }

    int32_t bias_q = (int32_t)roundf(b[oc] * Q_ONE);
    int16_t* out_plane = out_q + oc * hw;
    for (int p = 0; p < hw; p++) {
      int32_t scaled = (int32_t)(((int64_t)acc_plane[p] * scale_q16) >> 16);
      out_plane[p] = clamp_q16(scaled + bias_q);
    }
  }
}

void conv2d_3x3_q9_cat(int16_t* out_q, const int16_t* in_a, int c_a, const int16_t* in_b, int c_b,
                       int H, int W, int out_c, int layer_idx) {
  const int8_t* w = get_layer_w(layer_idx);
  const float* b = rf_biases + rf_b_offsets[layer_idx];
  const int32_t scale_q16 = (int32_t)roundf(rf_w_scales[layer_idx] * 65536.0f);
  const int hw = H * W;
  const int total_in_c = c_a + c_b;
  static int32_t acc_plane[24 * 24];

  for (int oc = 0; oc < out_c; oc++) {
    memset(acc_plane, 0, hw * sizeof(int32_t));
    for (int ic = 0; ic < total_in_c; ic++) {
      const int16_t* in_plane = (ic < c_a) ? (in_a + ic * hw) : (in_b + (ic - c_a) * hw);
      const int8_t* k = w + ((oc * total_in_c + ic) * 9);
      int32_t k0 = k[0], k1 = k[1], k2 = k[2];
      int32_t k3 = k[3], k4 = k[4], k5 = k[5];
      int32_t k6 = k[6], k7 = k[7], k8 = k[8];

      for (int y = 1; y < H - 1; y++) {
        const int16_t* r0 = in_plane + (y - 1) * W;
        const int16_t* r1 = in_plane + y * W;
        const int16_t* r2 = in_plane + (y + 1) * W;
        int32_t* op = acc_plane + y * W;
        for (int x = 1; x < W - 1; x++) {
          op[x] += r0[x - 1] * k0 + r0[x] * k1 + r0[x + 1] * k2
                   + r1[x - 1] * k3 + r1[x] * k4 + r1[x + 1] * k5
                   + r2[x - 1] * k6 + r2[x] * k7 + r2[x + 1] * k8;
        }
      }

      for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
          if (y > 0 && y < H - 1 && x > 0 && x < W - 1) continue;
          int32_t acc = 0;
          for (int ky = -1; ky <= 1; ky++) {
            int iy = y + ky;
            if (iy < 0 || iy >= H) continue;
            for (int kx = -1; kx <= 1; kx++) {
              int ix = x + kx;
              if (ix < 0 || ix >= W) continue;
              acc += (int32_t)k[(ky + 1) * 3 + (kx + 1)] * (int32_t)in_plane[iy * W + ix];
            }
          }
          acc_plane[y * W + x] += acc;
        }
      }
    }

    int32_t bias_q = (int32_t)roundf(b[oc] * Q_ONE);
    int16_t* out_plane = out_q + oc * hw;
    for (int p = 0; p < hw; p++) {
      int32_t scaled = (int32_t)(((int64_t)acc_plane[p] * scale_q16) >> 16);
      out_plane[p] = clamp_q16(scaled + bias_q);
    }
  }
}

void conv2d_1x1_q9(int16_t* out_q, const int16_t* in_q, int H, int W, int in_c, int out_c, int layer_idx) {
  const int8_t* w = get_layer_w(layer_idx);
  const float* b = rf_biases + rf_b_offsets[layer_idx];
  const int32_t scale_q16 = (int32_t)roundf(rf_w_scales[layer_idx] * 65536.0f);
  const int hw = H * W;

  for (int oc = 0; oc < out_c; oc++) {
    int32_t bias_q = (int32_t)roundf(b[oc] * Q_ONE);
    int16_t* out_plane = out_q + oc * hw;
    const int8_t* w_row = w + oc * in_c;
    for (int p = 0; p < hw; p++) {
      int32_t acc = 0;
      for (int ic = 0; ic < in_c; ic++) acc += (int32_t)w_row[ic] * (int32_t)in_q[ic * hw + p];
      int32_t scaled = (int32_t)(((int64_t)acc * scale_q16) >> 16);
      out_plane[p] = clamp_q16(scaled + bias_q);
    }
  }
}

void conv2d_1x1_q9_cat(int16_t* out_q, const int16_t* in_a, int c_a, const int16_t* in_b, int c_b,
                       int H, int W, int out_c, int layer_idx) {
  const int8_t* w = get_layer_w(layer_idx);
  const float* b = rf_biases + rf_b_offsets[layer_idx];
  const int32_t scale_q16 = (int32_t)roundf(rf_w_scales[layer_idx] * 65536.0f);
  const int hw = H * W;
  const int total_in_c = c_a + c_b;

  for (int oc = 0; oc < out_c; oc++) {
    int32_t bias_q = (int32_t)roundf(b[oc] * Q_ONE);
    int16_t* out_plane = out_q + oc * hw;
    const int8_t* w_row = w + oc * total_in_c;
    for (int p = 0; p < hw; p++) {
      int32_t acc = 0;
      for (int ic = 0; ic < total_in_c; ic++) {
        const int16_t* in_plane = (ic < c_a) ? (in_a + ic * hw) : (in_b + (ic - c_a) * hw);
        acc += (int32_t)w_row[ic] * (int32_t)in_plane[p];
      }
      int32_t scaled = (int32_t)(((int64_t)acc * scale_q16) >> 16);
      out_plane[p] = clamp_q16(scaled + bias_q);
    }
  }
}

void avgpool2x2_q9(int16_t* out, const int16_t* in, int H, int W, int C) {
  int H2 = H / 2, W2 = W / 2;
  for (int c = 0; c < C; c++) {
    const int16_t* ip = in + c * H * W;
    int16_t* op = out + c * H2 * W2;
    for (int y = 0; y < H2; y++) {
      for (int x = 0; x < W2; x++) {
        int32_t sum = (int32_t)ip[(2 * y) * W + (2 * x)]
                      + (int32_t)ip[(2 * y) * W + (2 * x + 1)]
                      + (int32_t)ip[(2 * y + 1) * W + (2 * x)]
                      + (int32_t)ip[(2 * y + 1) * W + (2 * x + 1)];
        op[y * W2 + x] = (int16_t)(sum >> 2);
      }
    }
  }
}

void upsample2x2_q9(int16_t* out, const int16_t* in, int H, int W, int C) {
  int H2 = H * 2, W2 = W * 2;
  for (int c = 0; c < C; c++) {
    const int16_t* ip = in + c * H * W;
    int16_t* op = out + c * H2 * W2;
    for (int y = 0; y < H; y++) {
      for (int x = 0; x < W; x++) {
        int16_t v = ip[y * W + x];
        op[(2 * y) * W2 + (2 * x)] = v;
        op[(2 * y) * W2 + (2 * x + 1)] = v;
        op[(2 * y + 1) * W2 + (2 * x)] = v;
        op[(2 * y + 1) * W2 + (2 * x + 1)] = v;
      }
    }
  }
}

int16_t buf_d1[16 * 24 * 24];     
int16_t buf_d2[32 * 12 * 12];     
int16_t buf_m[64 * 6 * 6];        
int16_t buf_tmp[16 * 24 * 24];    
int16_t buf_up[32 * 24 * 24];     
int16_t xt_q9[3 * 24 * 24];       
int16_t vt_q9[3 * 24 * 24];      
float img_x[3 * 24 * 24];         
float img_v_cond[3 * 24 * 24];   
float img_v_uncond[3 * 24 * 24];  

void run_resblock_q9(int16_t* out, const int16_t* in, int H, int W, int in_c, int out_c,
                     const int16_t* cond, int idx_c1, int idx_cond, int idx_c2, int idx_skip) {
  int hw = H * W;
  int16_t proj[64];
  linear_q9(proj, cond, COND_DIM, out_c, idx_cond);
  conv2d_3x3_q9(buf_tmp, in, H, W, in_c, out_c, idx_c1);
  for (int c = 0; c < out_c; c++) {
    int32_t p = proj[c];
    int16_t* plane = buf_tmp + c * hw;
    for (int i = 0; i < hw; i++) plane[i] = clamp_q16((int32_t)silu_q9(plane[i]) + p);
  }
  conv2d_3x3_q9(out, buf_tmp, H, W, out_c, out_c, idx_c2);
  for (int i = 0; i < out_c * hw; i++) out[i] = silu_q9(out[i]);
  conv2d_1x1_q9(buf_tmp, in, H, W, in_c, out_c, idx_skip);
  for (int i = 0; i < out_c * hw; i++) out[i] = clamp_q16((int32_t)out[i] + (int32_t)buf_tmp[i]);
}
void run_resblock_cat_q9(int16_t* out, const int16_t* in_a, int c_a, const int16_t* in_b, int c_b,
                         int H, int W, int out_c, const int16_t* cond,
                         int idx_c1, int idx_cond, int idx_c2, int idx_skip) {
  int hw = H * W;
  int16_t proj[64];
  linear_q9(proj, cond, COND_DIM, out_c, idx_cond);
  conv2d_3x3_q9_cat(buf_tmp, in_a, c_a, in_b, c_b, H, W, out_c, idx_c1);
  for (int c = 0; c < out_c; c++) {
    int32_t p = proj[c];
    int16_t* plane = buf_tmp + c * hw;
    for (int i = 0; i < hw; i++) plane[i] = clamp_q16((int32_t)silu_q9(plane[i]) + p);
  }
  conv2d_3x3_q9(out, buf_tmp, H, W, out_c, out_c, idx_c2);
  for (int i = 0; i < out_c * hw; i++) out[i] = silu_q9(out[i]);
  conv2d_1x1_q9_cat(buf_tmp, in_a, c_a, in_b, c_b, H, W, out_c, idx_skip);
  for (int i = 0; i < out_c * hw; i++) out[i] = clamp_q16((int32_t)out[i] + (int32_t)buf_tmp[i]);
}
void unet_forward_rf24(float* v_out, const float* xt, float t_val, int label) {
  int16_t sin_t[COND_DIM], cond[COND_DIM];
  int half = COND_DIM / 2;
  for (int i = 0; i < half; i++) {
    float freq = expf(-logf(10000.0f) * (float)i / (float)half);
    float arg = (t_val * 1000.0f) * freq;
    sin_t[i] = (int16_t)roundf(sinf(arg) * Q_ONE);
    sin_t[i + half] = (int16_t)roundf(cosf(arg) * Q_ONE);
  }
  linear_q9(cond, sin_t, COND_DIM, COND_DIM, 0);
  const int8_t* emb_w = get_layer_w(1) + label * COND_DIM;
  float emb_scale = rf_w_scales[1];
  for (int i = 0; i < COND_DIM; i++) {
    int32_t e_q = (int32_t)roundf((float)emb_w[i] * emb_scale * Q_ONE);
    cond[i] = clamp_q16((int32_t)silu_q9(cond[i]) + e_q);
  }
  for (int i = 0; i < 3 * 24 * 24; i++) {
    xt_q9[i] = clamp_q16((int32_t)roundf(xt[i] * Q_ONE));
  }
  // Encoder: 24x24 -> 12x12 -> 6x6
  run_resblock_q9(buf_d1, xt_q9, 24, 24, 3, 16, cond, 2, 3, 4, 5);
  avgpool2x2_q9(buf_up, buf_d1, 24, 24, 16);
  run_resblock_q9(buf_d2, buf_up, 12, 12, 16, 32, cond, 6, 7, 8, 9);
  avgpool2x2_q9(buf_up, buf_d2, 12, 12, 32);
  run_resblock_q9(buf_m, buf_up, 6, 6, 32, 64, cond, 10, 11, 12, 13);
  // Decoder: 6x6 -> 12x12 -> 24x24
  upsample2x2_q9(buf_up, buf_m, 6, 6, 64);
  run_resblock_cat_q9(buf_d2, buf_up, 64, buf_d2, 32, 12, 12, 32, cond, 14, 15, 16, 17);
  upsample2x2_q9(buf_up, buf_d2, 12, 12, 32);
  run_resblock_cat_q9(buf_d1, buf_up, 32, buf_d1, 16, 24, 24, 16, cond, 18, 19, 20, 21);
  conv2d_1x1_q9(vt_q9, buf_d1, 24, 24, 16, 3, 22);
  for (int i = 0; i < 3 * 24 * 24; i++) {
    v_out[i] = (float)vt_q9[i] * INV_Q_ONE;
  }
}
int prompt_to_label(String p) {
  p.toLowerCase();
  p.trim();
  if (p.length() == 1 && p[0] >= '0' && p[0] <= '9') return p[0] - '0';
  if (p.indexOf("plane") >= 0 || p.indexOf("самол") >= 0 || p.indexOf("авиа") >= 0) return 0;
  if (p.indexOf("car") >= 0 || p.indexOf("auto") >= 0 || p.indexOf("машин") >= 0 || p.indexOf("авто") >= 0) return 1;
  if (p.indexOf("bird") >= 0 || p.indexOf("птиц") >= 0 || p.indexOf("птич") >= 0) return 2;
  if (p.indexOf("cat") >= 0 || p.indexOf("кошк") >= 0 || p.indexOf("кот") >= 0) return 3;
  if (p.indexOf("deer") >= 0 || p.indexOf("олен") >= 0) return 4;
  if (p.indexOf("dog") >= 0 || p.indexOf("собак") >= 0 || p.indexOf("пес") >= 0 || p.indexOf("пёс") >= 0) return 5;
  if (p.indexOf("frog") >= 0 || p.indexOf("лягуш") >= 0 || p.indexOf("жаб") >= 0) return 6;
  if (p.indexOf("horse") >= 0 || p.indexOf("лошад") >= 0 || p.indexOf("кон") >= 0) return 7;
  if (p.indexOf("ship") >= 0 || p.indexOf("boat") >= 0 || p.indexOf("кораб") >= 0 || p.indexOf("лодк") >= 0) return 8;
  if (p.indexOf("truck") >= 0 || p.indexOf("грузо") >= 0 || p.indexOf("фур") >= 0) return 9;
  return 8;
}
void generate_rf24_and_send(uint32_t seed, int steps, float cfg, int label) {
  rng_state = seed ? seed : (millis() ^ esp_random());
  for (int i = 0; i < 3 * 24 * 24; i++) {
    img_x[i] = rand_randn();
  }
  unsigned long t0 = micros();
  float dt = 1.0f / (float)steps;
  // Rectified Flow Euler ODE integration from t = 0.0 -> 1.0
  for (int s = 0; s < steps; s++) {
    float t_val = ((float)s + 0.5f) * dt;
    unet_forward_rf24(img_v_cond, img_x, t_val, label);
    unet_forward_rf24(img_v_uncond, img_x, t_val, RF_NULL_CLASS);
    for (int i = 0; i < 3 * 24 * 24; i++) {
      float v_guided = img_v_uncond[i] + cfg * (img_v_cond[i] - img_v_uncond[i]);
      img_x[i] += v_guided * dt;
    }
    Serial.printf("STEP %d/%d\n", s + 1, steps);
    yield();
  }
  static uint8_t rgb_hwc[32 * 32 * 3];
  for (int y = 0; y < 32; y++) {
    float fy = ((float)y + 0.5f) * (24.0f / 32.0f) - 0.5f;
    if (fy < 0.0f) fy = 0.0f;
    if (fy > 23.0f) fy = 23.0f;
    int y0 = (int)fy;
    int y1 = (y0 < 23) ? (y0 + 1) : 23;
    float wy = fy - (float)y0;
    for (int x = 0; x < 32; x++) {
      float fx = ((float)x + 0.5f) * (24.0f / 32.0f) - 0.5f;
      if (fx < 0.0f) fx = 0.0f;
      if (fx > 23.0f) fx = 23.0f;
      int x0 = (int)fx;
      int x1 = (x0 < 23) ? (x0 + 1) : 23;
      float wx = fx - (float)x0;
      for (int c = 0; c < 3; c++) {
        const float* plane = img_x + c * 576;
        float v00 = plane[y0 * 24 + x0];
        float v01 = plane[y0 * 24 + x1];
        float v10 = plane[y1 * 24 + x0];
        float v11 = plane[y1 * 24 + x1];
        float v = (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01)
                  + wy * ((1.0f - wx) * v10 + wx * v11);
        float px = (v + 1.0f) * 127.5f;
        if (px < 0.0f) px = 0.0f;
        if (px > 255.0f) px = 255.0f;
        rgb_hwc[(y * 32 + x) * 3 + c] = (uint8_t)(px + 0.5f);
      }
    }
  }
  static char b64_out[4120];
  size_t olen = 0;
  mbedtls_base64_encode((unsigned char*)b64_out, sizeof(b64_out), &olen, rgb_hwc, sizeof(rgb_hwc));
  b64_out[olen] = '\0';
  unsigned long total_us = micros() - t0;
  Serial.printf("PROF total=%lu\n", total_us);
  Serial.print("IMG ");
  Serial.println(b64_out);
}
void setup() {
  Serial.begin(115200);
  delay(1200);
  size_t max_blk = ESP.getMaxAllocHeap();
  if (max_blk > 4096) {
    sram_weight_bytes = max_blk - 2048;
    if (sram_weight_bytes > sizeof(rf_weights)) sram_weight_bytes = sizeof(rf_weights);
    sram_weights = (int8_t*)malloc(sram_weight_bytes);
    if (sram_weights) memcpy(sram_weights, rf_weights, sram_weight_bytes);
    else sram_weight_bytes = 0;
  }
  Serial.printf("READY Cached %u/%u weights | Free SRAM: %d)\n",
                (unsigned)sram_weight_bytes, (unsigned)sizeof(rf_weights), ESP.getFreeHeap());
}
void loop() {
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.startsWith("GEN ")) {
      int bar = line.indexOf('|');
      String params = (bar > 0) ? line.substring(4, bar) : line.substring(4);
      String prompt = (bar > 0) ? line.substring(bar + 1) : "корабль";
      uint32_t seed = 1;
      int steps = 8;
      float cfg = 2.0f;
      sscanf(params.c_str(), "%lu %d %f", &seed, &steps, &cfg);
      int label = prompt_to_label(prompt);
      generate_rf24_and_send(seed, steps, cfg, label);
    } else if (line.length() > 0) {
      int label = prompt_to_label(line);
      generate_rf24_and_send(0, 8, 2.0f, label);
    }
  }
}