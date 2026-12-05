from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="اشرح لي فكرة الـ RAG في سطرين فقط."
)

print(response.text)
