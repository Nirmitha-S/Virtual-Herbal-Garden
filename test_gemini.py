from google import genai

client = genai.Client(api_key="AIzaSyDGCk71q-EeuF_BWgd_rpYZjPy34dgqStg")

res = client.models.generate_content(
    model="models/gemini-1.0-pro",
    contents="Say hello"
)

print(res.text)
