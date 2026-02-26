from sglang import Engine
from io import BytesIO
from PIL import Image
import numpy as np
from sglang.srt.parser.conversation import chat_templates

def _preprocess_for_sglang(inputs: dict):
    image_main = inputs['image_main']   # numpy array
    image_wrist = inputs['image_wrist'] # numpy array
    instruction = inputs.get('instruction', "")

    # 1. 转为 PIL Image
    pil_main = Image.fromarray(image_main)
    pil_wrist = Image.fromarray(image_wrist)

    # 2. (可选) 如果你必须强制 Resize 到 512/256，在这里做
    # 注意：Qwen2-VL 擅长处理动态分辨率，强行 Resize 可能会降低性能
    # 如果必须保留原本逻辑：
    pil_main = pil_main.resize((512, 512))
    pil_wrist = pil_wrist.resize((256, 256))

    return {
        # 直接返回 PIL 对象列表
        "image_list": [pil_main, pil_wrist], 
        "instruction": instruction
    }

def main1():

    model_path = "/inspire/hdd/global_user/yangyi-253108120173/inspire_shared/mount/advanced-machine-learning-and-deep-learning-applications/cyy/ckpts/Qwen/Qwen2.5-VL-3B-Instruct"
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

def main():
    model_path = "/inspire/hdd/global_user/yangyi-253108120173/inspire_shared/mount/advanced-machine-learning-and-deep-learning-applications/cyy/ckpts/mantis/mllm_backbone"
    chat_template = "qwen2-vl"
    mllm_engine = Engine(model_path=model_path, chat_template=chat_template, log_level="warning", enable_return_hidden_states=True)
    
    # 构造假输入
    test_input = {
        "image_main": np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8),
        "image_wrist": np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8),
        "instruction": "Pick up the red cup"
    }
    
    ans = _preprocess_for_sglang(test_input)
    input_images = ans['image_list']
    caption = ans['instruction']
    
    flat_input_images = []
    if input_images:
        for item in input_images:
            if isinstance(item, list):
                flat_input_images.extend(item)
            else:
                flat_input_images.append(item)
                
    conv = chat_templates[chat_template].copy()
    conv.append_message(conv.roles[0], f"{caption}: {conv.image_token * len(flat_input_images)}")
    conv.append_message(conv.roles[1], "")
    conv.image_data = flat_input_images
    print(conv.get_prompt())
    print("input_images", flat_input_images)
    for i in flat_input_images:
        print(i)
        print(type(i))
    

    mllm_output = mllm_engine.generate(
        prompt=conv.get_prompt(),
        image_data = flat_input_images,
        return_hidden_states=True,
    )
    print("MLLM output:")
    print(mllm_output.keys())

    
if __name__ == "__main__":

    main()