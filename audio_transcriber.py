from config import client


def audio_to_text(audio_file_path):

    with open(audio_file_path, "rb") as audio_file:

        transcript = client.audio.transcriptions.create(
            model="gpt-4o-transcribe",
            file=audio_file
        )

    return transcript.text