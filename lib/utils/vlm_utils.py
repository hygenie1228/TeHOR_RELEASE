import base64
import io
import os
import sys
import requests
from PIL import Image


def encode_image_base64(image_path: str) -> str:
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        # Keep aspect ratio while ensuring max(width, height) <= 512.
        img.thumbnail((512, 512), Image.Resampling.LANCZOS)
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG")
        base64_encoded_data = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return base64_encoded_data


HOLISTIC_PROMPT = """
### TASK ###
Your goal is to provide a detailed description of the given image, which depicts the interaction between a person and an object.

- Focus only on the person whose body center is closest to the image center.
- Identify the object most directly interacted with and state the action.
- Output must be one sentence, no explanations, labels, or reasoning.
- Additionally, explicitly output the single object that is most directly interacted with.

### OUTPUT FORMAT ###
Output: {{interacting object}}, {{description}}

### OUTPUT EXAMPLE ###
Example 1 - Output: soccer ball, A woman is playing soccer on a grassy field, dribbling the ball.
Example 2 - Output: small box, A man is seated on a small box with legs crossed.
Example 3 - Output: chair, A woman is moving a chair with one hand.
"""

CONTACT_PROMPT = """
### TASK ###
Your goal is to list the body parts of the person in the given image that are in direct physical contact with the object.

- Choose ONLY from this pre-defined list (multi-select allowed): head, neck, torso, hips, left shoulder, right shoulder, left arm, right arm, left elbow, right elbow, left hand, right hand, left thigh, right thigh, left knee, right knee, left foot, right foot
- The interacting object and reference description are provided as follows: "{object}", "{description}".
- Focus only on the person whose body center is closest to the image center.
- Identify the object most directly interacted with and state the action.
- IMPORTANT: "left" means the person's anatomical left side, and "right" means the person's anatomical right side.
- Do NOT use the viewer's, camera's, or image's left/right.
- Even if the person is facing the camera, their left/right may appear reversed in the image. Still use the person's own left/right.
- First infer the person's body orientation, then decide which contacting limb belongs to the person's left or right side.
- If no clear physical contact is visible, output none.

### OUTPUT FORMAT ###
Output: {{comma-separated list}}

### OUTPUT EXAMPLE ###
Example 1 - Output: right hand
Example 2 - Output: left foot, right foot
Example 3 - Output: none
"""

def _call_openai(base64_image: str, prompt: str, api_key: str, model_type: str) -> str:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = {
        "model": model_type,
        "input": [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{base64_image}",
                    }
                ],
            },
        ],
        "max_output_tokens": 800,
    }
    response = requests.post(
        "https://api.openai.com/v1/responses",
        headers=headers,
        json=payload,
        timeout=60,
    )
    if not response.ok:
        raise RuntimeError(f"{response.status_code} {response.text}")
    data = response.json()
    if data.get("output_text"):
        return data["output_text"].strip()
    text_chunks = []
    for item in data.get("output", []):
        for content in item.get("content", []):
            if content.get("type") in {"output_text", "text"}:
                text_chunks.append(content.get("text", ""))
    text = "".join(text_chunks).strip()
    if not text:
        snippet = str(data)[:500]
        raise RuntimeError(f"empty text from responses API: {snippet}")
    return text


def _strip_output_prefix(text: str) -> str:
    stripped = text.strip()
    if stripped.lower().startswith("output:"):
        return stripped.split(":", 1)[1].strip()
    return stripped


def _parse_scene_output(text: str):
    content = _strip_output_prefix(text)
    if "," not in content:
        return "", ""
    interacting_object, description = content.split(",", 1)
    return interacting_object.strip(), description.strip()


def _is_valid_openai_key(value: str) -> bool:
    if not value:
        return False
    if any(ch.isspace() for ch in value):
        return False
    return value.startswith("sk-") and len(value) >= 20


def _manual_prompt_entry():
    print("\033[92m[Warning] openai.env is missing or invalid, switching to terminal input mode.\033[0m")
    if not sys.stdin.isatty():
        raise RuntimeError("Interactive terminal input is required to enter prompts manually.")

    interacting_object = input('What is "interacting object"?\n').strip()
    description = input("Please describe human-object interaction.\n").strip()
    contact_parts = input("What is contact human parts?\n").strip()

    if not interacting_object:
        interacting_object = "unknown"
    if not description:
        description = "unknown"
    if not contact_parts:
        contact_parts = "none"

    return {
        "interacting_object": interacting_object,
        "description": description,
        "contact_parts": contact_parts,
    }


def _read_openai_api_key_if_valid(api_key_file: str):
    existing_key = ""
    if os.path.isfile(api_key_file):
        with open(api_key_file, "r", encoding="utf-8") as file:
            existing_key = file.read().strip()

    if _is_valid_openai_key(existing_key):
        return existing_key
    return None


def run_vlm(image_path, model_type="gpt-5", max_trials=3):
    """
    Run 2-step VLM prompting for HOI understanding.
    
    Args:
        image_path (str): Path to the input image.
        model_type (str): Model type to use for captioning.
        
    Returns:
        dict: {
            "interacting_object": str,
            "description": str,
            "contact_body_parts": str
        }
    """
    api_key_file = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "data", "openai.env")
    )
    openai_api_key = _read_openai_api_key_if_valid(api_key_file)
    if not openai_api_key:
        return _manual_prompt_entry()

    base64_image = encode_image_base64(image_path)
    interacting_object = ""
    interaction_desc = ""
    selected_model = model_type
    scene_raw = ""
    scene_error = ""
    for _ in range(max_trials):
        try:
            scene_raw = _call_openai(
                base64_image, HOLISTIC_PROMPT, openai_api_key, selected_model
            )
            interacting_object, interaction_desc = _parse_scene_output(scene_raw)
        except Exception as e:
            interacting_object, interaction_desc = "", ""
            scene_error = str(e)
        if interacting_object and interaction_desc:
            break

    if not interacting_object:
        interacting_object = "unknown"
    if not interaction_desc:
        interaction_desc = "unknown"
    body_parts_prompt = CONTACT_PROMPT.format(
        object=interacting_object,
        description=interaction_desc,
    )

    contact_body_parts = "none"
    contact_raw = ""
    contact_error = ""
    for _ in range(max_trials):
        try:
            contact_raw = _call_openai(
                base64_image, body_parts_prompt, openai_api_key, selected_model
            )
            parsed = _strip_output_prefix(contact_raw).strip().lower()
            if parsed:
                contact_body_parts = parsed
                break
        except Exception as e:
            contact_error = str(e)

    result = {
        "interacting_object": interacting_object,
        "description": interaction_desc,
        "contact_parts": contact_body_parts,
    }

    return result
