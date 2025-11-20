from PIL import Image
import os

def resize_images():
    """Resize PNG images to very small size"""
    input_folder = "."
    output_folder = "../small"
    
    os.makedirs(output_folder, exist_ok=True)
    
    for filename in os.listdir(input_folder):
        if filename.endswith('.png') and filename != 'img_resize.py':
            input_path = filename
            output_path = f"../small/{filename}"
            
            with Image.open(input_path) as img:
                # Very small size for minimal file size
                img.thumbnail((100, 100), Image.Resampling.LANCZOS)
                img.save(output_path, 'PNG', optimize=True)
                print(f"Resized {filename}")

if __name__ == "__main__":
    resize_images()
    print("Done!")