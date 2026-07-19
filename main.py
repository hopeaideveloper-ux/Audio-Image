from audio_transcriber import audio_to_text
from metrics import refine_prompt_with_metrics
from image_generator import generate_image


def audio_to_image_pipeline(audio_path):

    print("Transcribing audio...")

    text = audio_to_text(audio_path)

    print("Transcribed Text:")

    print(text)

    print("\nRefining prompt...")

    image_prompt = refine_prompt_with_metrics(text)

    print(image_prompt)

    print("\nGenerating image...")

    image_path = generate_image(image_prompt)

    print("\nImage saved as:")

    print(image_path)


if __name__ == "__main__":

    audio_to_image_pipeline("aud2.wav")