
from config import openai, meeting_summarizer_model, system_message,audio_filename,AUDIO_MODEL,quant_config,device,meeting_title,dtype
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
import torch

def get_transcription(audio_filename):
    audio_file = open(audio_filename, "rb")
    transcription = openai.audio.transcriptions.create(model=AUDIO_MODEL, file=audio_file, response_format="text")
    print(transcription)
    return transcription


def get_tokenizer(model):
    tokenizer = AutoTokenizer.from_pretrained(model)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

def get_model(model_name,dtype):

    if( device ==torch.device("mps")):
        max_memory = {
            "cpu": "12GiB",  # leave headroom for system
            "mps": "12GiB"  # about half your unified memory
        }
    else:
        max_memory = None

    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", quantization_config=quant_config ,   torch_dtype=dtype ,    low_cpu_mem_usage=True ,    max_memory=max_memory)
    return model


def get_prompt(meeting_title,transcription,system_message):
    user_prompt = f"Below is an extract transcript of a {meeting_title}. Please write minutes in markdown, including a summary with attendees, location and date; discussion points; takeaways; and action items with owners.\n{transcription}"
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_prompt}
    ]

    return messages



if __name__ == "__main__":
    print("🔹 Starting meeting minutes pipeline...\n")

    model_name = meeting_summarizer_model

    print("🎤 Step 1: Transcribing audio...")
    transcription = get_transcription(audio_filename)

    print(f"\n🧠 Step 2: Loading model: {model_name} ...")
    model = get_model(model_name, dtype)

    print("🔑 Step 3: Loading tokenizer...")
    tokenizer = get_tokenizer(model_name)

    print("📝 Step 4: Building prompt...")
    prompt = get_prompt(meeting_title, transcription, system_message)

    print("⚙️ Step 5: Tokenizing input...")
    encoded_inputs = tokenizer.apply_chat_template(
        prompt,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    # ensure dict format (input_ids + attention_mask) and move to device
    if isinstance(encoded_inputs, dict):
        inputs = {k: v.to(device) for k, v in encoded_inputs.items()}
    else:  # it returned a tensor, wrap it in a dict manually
        inputs = {"input_ids": encoded_inputs.to(device)}

    print("🚀 Step 6: Generating meeting minutes...")
    streamer = TextStreamer(tokenizer)
    outputs = model.generate(
        **inputs,
        max_new_tokens=2000,
        streamer=streamer,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

    print("🚀 Step 6: Generating meeting minutes...")
    streamer = TextStreamer(tokenizer)
    outputs = model.generate(
        **inputs,  # includes attention_mask now
        max_new_tokens=2000,
        streamer=streamer,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

    print("\n✅ Step 7: Decoding output...")
    from rich.console import Console
    from rich.markdown import Markdown
    console = Console()
    #result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True, clean_up_tokenization_spaces=True)

    console.print(Markdown(result))
    print("\n🎯 Done! Meeting minutes generated successfully.")


    # write to file
    output_file = "meeting_minutes.md"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(result)

    print(f"\n🎯 Done! Meeting minutes saved successfully to {output_file}")


