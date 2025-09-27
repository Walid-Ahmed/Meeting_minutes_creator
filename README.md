# Meeting Minutes Creator

This repository provides an **end-to-end pipeline** to automatically generate structured **meeting minutes** from an audio recording.  
It combines **OpenAI Whisper** for transcription and a **LLaMA-3.2 model** from Hugging Face for summarization into well-structured Markdown minutes.

---

## 🚀 Pipeline

1. **Transcription**  
   Audio is transcribed using `whisper-1` (OpenAI).

2. **Model Loading**  
   Loads `meta-llama/Llama-3.2-3B-Instruct` (with quantization if GPU/MPS is available).

3. **Prompt Construction**  
   A meeting-aware prompt (title, system message, transcription) is built.

4. **Summarization & Minutes Generation**  
   The model generates structured minutes (summary, discussion points, takeaways, action items).

5. **Output Storage**  
   Results are saved to `meeting_minutes.md`.

---

## 📂 Repository Structure

```
.
├── config.py              # Configuration (API keys, model, device selection)
├── run.py                 # Main pipeline script
├── meeting_minutes.md     # Generated minutes (sample output)
├── denver_extract.mp3     # Sample meeting audio
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

---

## 🔧 Installation

Clone the repo:

```bash
git clone https://github.com/Walid-Ahmed/Meeting_minutes_creator.git
cd Meeting_minutes_creator
```

Create a virtual environment and install dependencies:

```bash
python -m venv venv
source venv/bin/activate   # On Linux/Mac
venv\Scripts\activate      # On Windows

pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a `.env` file in the project root with:

```bash
OPENAI_API_KEY=your_openai_api_key
HF_TOKEN=your_huggingface_token
OPENWEATHER_API_KEY=your_weather_api_key   # optional
```

---

## ▶️ Usage

Run the full pipeline:

```bash
python run.py
```

You’ll see progress logs:

```
🔹 Starting meeting minutes pipeline...

🎤 Step 1: Transcribing audio...
🧠 Step 2: Loading model...
🔑 Step 3: Loading tokenizer...
📝 Step 4: Building prompt...
⚙️ Step 5: Tokenizing input...
🚀 Step 6: Generating meeting minutes...
✅ Step 7: Decoding output...

🎯 Done! Meeting minutes saved successfully to meeting_minutes.md
```

---

## 📝 Sample Output

Generated from `denver_extract.mp3`:

```markdown
# Minutes of Denver City Council Meeting
**Date:** Monday, October 9th  
**Location:** Denver City Council Chambers  
**Attendees:** Council members (Espinosa, Flynn, Gilmour, Cashman, Kenneche, Lopez, Martega, Ortega, Sussman), Clerk, Community guests  

### Summary
The council meeting recognized Indigenous Peoples Day, highlighting cultural contributions, environmental issues, and inclusivity.

### Discussion Points
- Symbolism of Confluence Week and logo design.  
- Council announcements (Halloween Parade, Oct 21st).  
- Proclamation 1127 adopted officially recognizing Indigenous Peoples Day.  
- Contributions of Indigenous tribes to Denver’s history.  

### Takeaways
- Inclusivity and cultural pride emphasized.  
- Commitment to addressing social challenges faced by Indigenous communities.  
- Ongoing need to preserve cultural heritage and public lands.  

### Action Items
- Councilman Lopez: Sponsor proclamation.  
- Clerk: Transmit proclamation to Denver American Indian Commission & others.  
- Council members: Support and co-sponsor proclamation.  
```

---

## 🛠 Requirements

See [`requirements.txt`](./requirements.txt).

---

## 📜 License

MIT License.
