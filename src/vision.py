import os
import base64
from groq import Groq
from config import MODEL_NAME

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def analyse_car_damage(uploaded_images):

    if not uploaded_images:
        return "No images uploaded."

    if len(uploaded_images) > 3:
        raise ValueError("Maximum 3 images per request.")

    prompt = """
Analyse the uploaded vehicle damage images.

Return a concise assessment containing:
1. Damage severity: Minor, Moderate, or Severe.
2. Brief damage summary.
3. Recommended inspection action.

Only describe visible damage.
Do not invent damage or estimate repair costs.
"""

    content = [
        {
            "type": "text",
            "text": prompt
        }
    ]

    for image in uploaded_images:

        image_bytes = image.getvalue()

        if len(image_bytes) > 20 * 1024 * 1024:
            raise ValueError(f"{image.name} exceeds 20 MB.")

        encoded_image = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        mime_type = image.type

        if mime_type not in ["image/jpeg", "image/png"]:
            raise ValueError("Only JPEG and PNG images are supported.")

        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime_type};base64,{encoded_image}"
                }
            }
        )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": content
            }
        ],
        temperature=0.2,
        max_completion_tokens=100
    )
    return response.choices[0].message.content
    