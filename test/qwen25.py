from sglang import Engine
from io import BytesIO
from PIL import Image
from sglang.srt.parser.conversation import chat_templates

def main():

    model_path = "/inspire/hdd/global_user/yangyi-253108120173/inspire_shared/mount/advanced-machine-learning-and-deep-learning-applications/cyy/ckpts/mantis/mllm_backbone"
    chat_template = "qwen2-vl"


    image = Image.open("/inspire/hdd/global_user/yangyi-253108120173/inspire_shared/mount/advanced-machine-learning-and-deep-learning-applications/cyy/piper-vla/test/image.png")

    conv = chat_templates[chat_template].copy()
    conv.append_message(conv.roles[0], f"What's shown here: {conv.image_token}?")
    conv.append_message(conv.roles[1], "")
    conv.image_data = [image]

    print("Generated prompt text:")
    print(conv.get_prompt())
    print(f"\nImage size: {image.size}")

    llm = Engine(model_path=model_path, chat_template=chat_template, log_level="warning")
    out = llm.generate(prompt=conv.get_prompt(), image_data=[image])
    print("Model response:")
    print(out["text"])
    
    
if __name__ == "__main__":
    main()