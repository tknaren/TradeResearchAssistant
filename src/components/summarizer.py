"""
Uses Google's Gemini API to summarize insights.
"""
import os
import google.generativeai as genai


class KPISummarizer:
    def __init__(self, api_key: str):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-pro")

    def summarize(self, insights: str):
        response = self.model.generate_content(insights)
        return response.text
