

from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import requests
import sys
import os

def load_model():
    print("Loading BLIP image captioning model (first run may take a minute)...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    print("Model loaded!\n")
    return processor, model

def generate_caption(image, processor, model, conditional_text=None):
    if conditional_text:
        inputs = processor(image, conditional_text, return_tensors="pt")
    else:
        inputs = processor(image, return_tensors="pt")

    out = model.generate(**inputs, max_new_tokens=50)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption

def load_image_from_path(path):
    return Image.open(path).convert("RGB")

def load_image_from_url(url):
    return Image.open(requests.get(url, stream=True).raw).convert("RGB")

def main():
    processor, model = load_model()

    print("=" * 50)
    print("   Image Captioning AI")
    print("=" * 50)
    print("Options:")
    print("  1. Caption an image from a file path")
    print("  2. Caption an image from a URL")
    print("  3. Use a sample image (demo)")
    print("  q. Quit")

    while True:
        choice = input("\nEnter choice: ").strip().lower()

        if choice == "q":
            print("Goodbye!")
            break

        elif choice == "1":
            path = input("Enter image file path: ").strip()
            if not os.path.exists(path):
                print("File not found.")
                continue
            image = load_image_from_path(path)

        elif choice == "2":
            url = input("Enter image URL: ").strip()
            try:
                image = load_image_from_url(url)
            except Exception as e:
                print(f"Failed to load image: {e}")
                continue

        elif choice == "3":
            
            url = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/280px-PNG_transparency_demonstration_1.png"
            print(f"Loading sample image...")
            try:
                image = load_image_from_url(url)
            except Exception:
                
                url = "http://images.cocodataset.org/val2017/000000039769.jpg"
                image = load_image_from_url(url)
        else:
            print("Invalid choice.")
            continue

        print("\nGenerating caption...")
        caption = generate_caption(image, processor, model)
        print(f"\n📸 Caption: {caption}")

        
        prompt = input("Enter a prompt for conditional captioning (or press Enter to skip): ").strip()
        if prompt:
            cond_caption = generate_caption(image, processor, model, conditional_text=prompt)
            print(f"📝 Conditional Caption: {cond_caption}")

if __name__ == "__main__":
    main()
