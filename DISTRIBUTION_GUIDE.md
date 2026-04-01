# Industrial SOP Generator Workspace 🚀

Welcome to the fully self-contained Stand Operating Procedure (SOP) generator codebase. 
This project marries a complex multi-stage Python pipeline (Object Detection, Action Recognition, VLM Analysis) with a clean React + Electron Desktop Application.

## Folder Contents
- `/backend_ai` - Contains strictly the AI models, pipeline orchestrator (`cli_entry.py`), and python modules.
- `/desktop_app` - Contains the React/Vite Frontend, CSS Styling, and the NodeJS (`server.cjs`) backend which manages the Python process interactions without UI crashing.

---

## 🛠️ Step 1: AI Backend Setup (Python)

To run the pipeline natively, you need to set up an isolated Python environment.

1. Open a terminal and navigate to the backend folder:
   ```bash
   cd backend_ai
   ```
2. Create and activate a Virtual Environment so packages don't clatter your system:
   **Windows:**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
   **Fedora/Linux:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install the specific pipeline requirements:
   ```bash
   pip install -r requirements.txt
   ```
   *(💡 **Pro Tip**: If you have an NVIDIA GPU, install CUDA PyTorch FIRST so inference finishes in seconds rather than minutes! Run: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`)*

---

## 🏎️ Step 2: The Logic Engine (Ollama)

This pipeline requires extremely fast, localized LLM and VLM processing using Ollama (which prevents external API fees and encodes security).

1. Install [Ollama](https://ollama.com).
2. Start your daemon/service (`ollama serve`).
3. Download the specific Vision Language and SOP generation models by running these two commands:
   ```bash
   ollama pull llava:7b
   ollama pull mistral
   ```

---

## 📺 Step 3: Launching the Desktop Application 

With the backend primed, you can now launch the user-facing interface, which will automatically orchestrate the AI for you.

1. Open a **new** terminal and navigate to the frontend folder:
   ```bash
   cd desktop_app
   ```
2. Install NodeJS Dependencies (you only do this once):
   ```bash
   npm install
   ```
3. Launch the Application!
   ```bash
   npm run electron-dev
   ```

Using the application is as simple as clicking **Select Video** and letting the AI pipeline handle the hard work via the SSE Event Stream. The UI will naturally transition through the "Booting → Extraction → AI Passes → LLM Generation" steps!
