from googleapiclient.discovery import build
import streamlit as st

youtube = build('youtube', 'v3', developerKey=st.secrets["DEVELOPER_KEY"])

request = youtube.videos().list(
    part="snippet",
    id="7PZaU0zrscY"
)
response = request.execute()
print(response)
