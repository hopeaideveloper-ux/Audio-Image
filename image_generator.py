import base64

from config import client


def generate_image(prompt, output_file="output.png"):

    image = client.images.generate(
        model="gpt-image-1",
        prompt=prompt,
        size="1024x1024"
    )

    image_base64 = image.data[0].b64_json

    image_bytes = base64.b64decode(image_base64)

    with open(output_file, "wb") as f:

        f.write(image_bytes)

    return output_file