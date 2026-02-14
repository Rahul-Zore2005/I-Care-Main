import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from groq import Groq
from serpapi import GoogleSearch
from deep_translator import GoogleTranslator

load_dotenv()

app = Flask(__name__)

# Configure Groq API
client = Groq(
    api_key=os.getenv("GROQ_API_KEY"),
)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_message = data.get('message')
    target_language = data.get('language', 'en')
    
    if not user_message:
        return jsonify({'error': 'No message provided'}), 400

    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are an eye-care assistant. You give general advice only. You are NOT a doctor. You must ALWAYS include a disclaimer: 'This chatbot does not provide medical diagnosis.' at the end of your response. If symptoms seem serious, suggest visiting an eye specialist."
                },
                {
                    "role": "user",
                    "content": user_message,
                }
            ],
            model="llama-3.3-70b-versatile",
        )
        bot_reply = chat_completion.choices[0].message.content
        
        # Translate response if target language is not English
        if target_language != 'en':
            try:
                bot_reply = GoogleTranslator(source='auto', target=target_language).translate(bot_reply)
            except Exception as trans_e:
                print(f"Translation Error: {trans_e}")
                # Fallback to English but append a note? Or just leave it as is.
                pass
        
        # Check for trigger phrases to suggest finding a clinic
        trigger_phrases = ["consult an eye specialist", "find a nearby clinic", "see a doctor", "visit an eye specialist", "ophthalmologist"]
        should_search = any(phrase in bot_reply.lower() for phrase in trigger_phrases)

        return jsonify({'response': bot_reply, 'should_search': should_search})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/search_clinics', methods=['POST'])
def search_clinics():
    location = request.json.get('location')  # Can be "City, State" or "lat,long"
    if not location:
        return jsonify({'error': 'No location provided'}), 400

    try:
        # Use SerpAPI to find eye specialists nearby
        params = {
            "engine": "google_local",
            "q": "eye specialist",
            "location": location,
            "google_domain": "google.com",
            "hl": "en",
            "gl": "us",
            "api_key": os.getenv("SERPAPI_KEY")
        }
        
        search = GoogleSearch(params)
        results = search.get_dict()
        local_results = results.get("local_results", [])
        
        clinics = []
        for result in local_results:
            clinics.append({
                "name": result.get("title"),
                "address": result.get("address"),
                "rating": result.get("rating"),
                "latitude": result.get("gps_coordinates", {}).get("latitude"),
                "longitude": result.get("gps_coordinates", {}).get("longitude")
            })
            
        return jsonify({'clinics': clinics})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
