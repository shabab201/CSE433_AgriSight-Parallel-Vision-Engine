import http.server
import socketserver
import subprocess
import io
from PIL import Image

PORT = 8000

class CustomHandler(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path == '/upload':
            try:
                content_length = int(self.headers.get('Content-Length', 0))
                body = self.rfile.read(content_length)
                
                boundary = self.headers['Content-Type'].split("boundary=")[1].encode()
                parts = body.split(b"--" + boundary)
                
                for part in parts:
                    if b"filename=" in part:
                        header_end = part.find(b"\r\n\r\n")
                        if header_end != -1:
                            raw_bytes = part[header_end + 4 : -2]
                            

                            img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                            filename = "uploaded_field.jpg"
                            img.save(filename, "JPEG", quality=95)
                            
   
                            subprocess.run(["./crop_openmp.exe", filename], check=True)
                            subprocess.run(["python", "plot_results.py"], check=True)

                            self.send_response(200)
                            self.send_header('Content-type', 'application/json')
                            self.end_headers()
                            self.wfile.write(b'{"status": "success"}')
                            return
            except Exception as e:
                print("Upload/Processing Error:", e)

        self.send_response(400)
        self.end_headers()

with socketserver.TCPServer(("", PORT), CustomHandler) as httpd:
    print(f"Server running at http://localhost:{PORT}")
    print("Ready! Supports JPG, PNG, WEBP, and AVIF images.")
    httpd.serve_forever()