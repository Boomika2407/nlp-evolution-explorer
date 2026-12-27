NLP Evolution Explorer

An interactive web app that shows how natural language processing moved from counting words to Transformers.

Features

Timeline from bag of words to large models
Bag of words, TF-IDF, a tiny browser-trained skip-gram model and a tokenizer view
Encoder (DistilBERT), decoder (DistilGPT-2) and encoder-decoder (T5-small) demos
Self, masked and cross-attention heatmaps with head selection
Architecture diagrams, hand calculations, commented code, compare page and quiz

Tech stack :
HTML, CSS, JavaScript, Transformers.js, Python, PyTorch, Hugging Face Transformers

Run locally:
git clone <https://github.com/Boomika2407/nlp-evolution-explorer>
python -m pip install -r requirements.txt
python server.py

Open http://localhost:8000. Internet is needed for fonts and for model downloads on first use.

Project structure

File	Purpose
index.html, style.css	 - Landing page and theme
explore.html	         - Method pages
app.js	               - Core methods
extra.js	             - Tokenizer, compare, animation
ui.js	                 - Examples, Python snippets, attention controls
calc.js,quiz.html	     - Hand calculations and quiz
diagrams.js            - Architecture diagrams
server.py	             - Web server and attention weights

Limitations

The models are small and can give wrong output.
Hand calculations mostly use toy numbers.
The server is meant for local use, so static hosting will not show the attention heatmap.
