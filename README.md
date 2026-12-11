# RectifiedFlow-ESP32C3
An attempt to run a custom Rectified Flow 115K parameter transformer in int8 on a ESP32C3.

# Status

This project isn't ready for use. This transformer still makes bad photos compared to the float32 (PC) variant.
| Platforms | Output |
| --- | --- |
| ![PC](assets/preview_pc.png) | PC |
| ![Hardware](assets/out.png) | ESP32-C3 |

# How to use

1. Download the project.

2. Open rectifiedflowC3.ino. (the model is already there)

3. Flash it to your ESP32-C3! (Don't forget to set your board!)

4. Run client.py to talk to the ESP32-C3 via Base64 (example: python client.py "frog" --port COM3 --steps 8 --cfg 2.5)
