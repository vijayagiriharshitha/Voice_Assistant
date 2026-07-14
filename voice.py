import datetime
import os
import re
import threading
import time
import webbrowser
import smtplib
from email.message import EmailMessage
import speech_recognition as sr
import pyttsx3
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# CONFIGURATION & API KEYS
# ==========================================
# Securely fetch credentials from environment variables or fill them below
WEATHER_API_KEY = os.environ.get("OPENWEATHER_API_KEY", "YOUR_OPENWEATHER_API_KEY")
EMAIL_ADDRESS = os.environ.get("SENDER_EMAIL", "your_test_email@gmail.com")
EMAIL_PASSWORD = os.environ.get("SENDER_APP_PASSWORD", "your_app_password")

class AdvancedVoiceAssistant:
    def __init__(self):
        # Initialize text-to-speech engine
        self.engine = pyttsx3.init()
        self.recognizer = sr.Recognizer()
        
        # Define basic NLU Intents for parsing free-form speech
        self.intents = {
            "greeting": ["hello", "hi", "hey assistant", "wake up", "good morning", "good afternoon"],
            "time_date": ["what time is it", "tell me the date", "current time", "what day is today"],
            "weather": ["how is the weather", "is it raining", "what is the temperature outside", "forecast"],
            "search": ["search google for", "look up on the web", "google search"],
            "reminder": ["set a reminder", "remind me in", "start a timer for"],
            "email": ["send an email", "compose an email to", "voice email"],
            "exit": ["stop", "exit", "goodbye", "bye", "shutdown"]
        }
        self.prepare_nlu()

    def speak(self, text):
        """Outputs text to both console and speaker simultaneously."""
        print(f"Assistant: {text}")
        self.engine.say(text)
        self.engine.runAndWait()

    def listen(self):
        """Captures clear microphone input and converts it to string."""
        with sr.Microphone() as source:
            print("\nListening...")
            self.recognizer.adjust_for_ambient_noise(source, duration=1)
            try:
                audio = self.recognizer.listen(source, timeout=5, phrase_time_limit=8)
                print("Processing...")
                query = self.recognizer.recognize_google(audio)
                print(f"User: {query}")
                return query.lower()
            except sr.WaitTimeoutError:
                return ""
            except sr.UnknownValueError:
                self.speak("I didn't quite catch that. Could you repeat it?")
                return ""
            except sr.RequestError:
                self.speak("Network error. Please check your internet connection.")
                return ""

    def prepare_nlu(self):
        """Prepares a simple TF-IDF Model to parse user intents dynamically."""
        self.intent_labels = []
        self.intent_docs = []
        for intent, phrases in self.intents.items():
            for phrase in phrases:
                self.intent_docs.append(phrase)
                self.intent_labels.append(intent)
        
        self.vectorizer = TfidfVectorizer()
        self.X = self.vectorizer.fit_transform(self.intent_docs)

    def predict_intent(self, text):
        """Predicts intent based on mathematical phrase similarity."""
        if not text:
            return "unknown"
        
        # Check explicit extraction intents first
        if "search for" in text or "google" in text:
            return "search"
        if "remind me" in text or "timer" in text:
            return "reminder"
        
        # Fall back to ML Cosine Similarity
        query_vec = self.vectorizer.transform([text])
        similarities = cosine_similarity(query_vec, self.X).flatten()
        max_idx = similarities.argmax()
        
        if similarities[max_idx] > 0.25: # Confidence threshold
            return self.intent_labels[max_idx]
        return "unknown"

    # ==========================================
    # CORE FEATURES & SKILLS
    # ==========================================

    def fetch_weather(self):
        """Asks user for city and fetches live conditions via API."""
        self.speak("Which city's weather would you like to check?")
        city = self.listen()
        if not city: return
        
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_API_KEY}&units=metric"
        try:
            res = requests.get(url).json()
            if res.get("cod") == 200:
                temp = res["main"]["temp"]
                desc = res["weather"][0]["description"]
                self.speak(f"The current weather in {city.capitalize()} is {desc} with a temperature of {temp}°C.")
            else:
                self.speak("Sorry, I couldn't find details for that location.")
        except Exception:
            self.speak("Unable to connect to the weather service right now.")

    def handle_web_search(self, text):
        """Extracts search query dynamically and opens it in the browser."""
        # Strip out command phrases
        clean_query = re.sub(r'(search for|google search|look up on the web|google)', '', text).strip()
        if not clean_query:
            self.speak("What should I search for?")
            clean_query = self.listen()
        
        if clean_query:
            self.speak(f"Searching the web for {clean_query}...")
            webbrowser.open(url=f"https://www.google.com/search?q={clean_query}")

    def send_voice_email(self):
        """Automates emails completely using voice steps."""
        self.speak("Who is the recipient email address?")
        recipient = self.listen().replace(" ", "") # basic formatting cleanup
        # Simple email pattern cleanup if voice reads 'at' instead of '@'
        if "at" in recipient and "@" not in recipient:
            recipient = recipient.replace("at", "@")

        self.speak("What is the subject?")
        subject = self.listen()

        self.speak("What should the email body say?")
        body = self.listen()

        if recipient and body:
            try:
                msg = EmailMessage()
                msg.set_content(body)
                msg['Subject'] = subject
                msg['From'] = EMAIL_ADDRESS
                msg['To'] = recipient

                # Secure connection using SMTP SSL/TLS
                with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
                    smtp.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
                    smtp.send_message(msg)
                self.speak("Email has been sent successfully!")
            except Exception as e:
                print(e)
                self.speak("Failed to deliver email. Please check your SMTP application credentials.")

    def threaded_reminder(self, delay_seconds, note):
        """Background process executing the timer alert safely."""
        time.sleep(delay_seconds)
        self.speak(f"🔔 TIMER ALERT: This is your reminder to: {note}")

    def set_reminder(self, text):
        """Parses seconds out of voice text and fires up a background daemon timer."""
        # Find numeric digits in user voice text using regex
        numbers = [int(s) for s in re.findall(r'\b\d+\b', text)]
        if not numbers:
            self.speak("How many seconds from now should I set the reminder?")
            voice_seconds = self.listen()
            numbers = [int(s) for s in re.findall(r'\b\d+\b', voice_seconds)]
        
        if numbers:
            seconds = numbers[0]
            self.speak(f"What should I remind you about?")
            note = self.listen() or "Time is up!"
            
            self.speak(f"Setting a timer for {seconds} seconds.")
            # Spin up a non-blocking thread daemon
            t = threading.Thread(target=self.threaded_reminder, args=(seconds, note), daemon=True)
            t.start()
        else:
            self.speak("I couldn't calculate the duration properly.")

    # ==========================================
    # MAIN WORKFLOW ROUTER
    # ==========================================
    def execute(self):
        self.speak("Advanced Voice Agent Online.")
        running = True
        
        while running:
            command = self.listen()
            if not command:
                continue
                
            intent = self.predict_intent(command)
            print(f"[Debug System Intent Match: {intent}]")

            if intent == "greeting":
                self.speak("Hello there! How can I assist you today?")
                
            elif intent == "time_date":
                now = datetime.datetime.now()
                self.speak(f"Right now it's {now.strftime('%I:%M %p')} on {now.strftime('%A, %B %d')}.")
                
            elif intent == "weather":
                self.fetch_weather()
                
            elif intent == "search":
                self.handle_web_search(command)
                
            elif intent == "reminder":
                self.set_reminder(command)
                
            elif intent == "email":
                self.send_voice_email()
                
            elif intent == "exit":
                self.speak("Shutting down core systems. Goodbye!")
                running = False
                
            else:
                self.speak("I am unsure how to map that action. Try asking me for the weather, an email dispatch, or a web search.")

if __name__ == "__main__":
    assistant = AdvancedVoiceAssistant()
    assistant.execute()