import socket
import time

# Target the GL.iNet router gateway
UDP_IP = "192.168.8.1"
UDP_PORT = 5005
MESSAGE = b"csi_trigger" 

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
print("Screaming at the router to generate tiny packets...")

while True:
    sock.sendto(MESSAGE, (UDP_IP, UDP_PORT))
    time.sleep(0.01) # Forces 100 separate packets per second