
mkdir ~/ai-practice && cd ~/ai-practice
python3 -m venv venv
source venv/bin/activate
pip install google-genai pydantic

create .env file

export GEMINI_API_KEY="তোমার-key-এখানে"

python -m pip install streamlit youtube-transcript-api langchain-core langchain-google-genai python-dotenv
streamlit run yt_app.py