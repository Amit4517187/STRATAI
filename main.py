import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# --- IMPORTS ---
import time
import google.generativeai as genai
from dotenv import load_dotenv
load_dotenv()
from ddgs import DDGS  # <--- NEW IMPORT
from colorama import Fore, Style
from IPython.display import Markdown, display

# --- SETUP API KEY ---
# This line reads the specific key from the loaded .env file.
my_google_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=my_google_key)

# --- OBSERVABILITY ---
class AgentLogger:
    @staticmethod
    def log(agent, action, content):
        timestamp = time.strftime("%H:%M:%S")
        color = Fore.GREEN if agent == "Scout" else Fore.CYAN if agent == "Analyst" else Fore.MAGENTA
        print(f"{Style.DIM}[{timestamp}]{Style.RESET_ALL} {color}{Style.BRIGHT}[{agent}]{Style.RESET_ALL} {action}")
        # Only print first 500 chars to keep logs clean
        clean_content = str(content).replace("\n", " ")
        print(f"{Fore.WHITE}{clean_content[:300]}..." if len(clean_content) > 300 else clean_content)
        print("-" * 40)

# --- UPDATED TOOL (More Robust) ---
def web_search_tool(query):
    AgentLogger.log("Tool", "Searching Web", query)
    try:
        # Using the new DDGS library structure
        results = DDGS().text(query, max_results=5)
        
        # Check if results exist
        if not results:
            return "No search results found. The company might be too niche or the search API is blocked."
            
        # Debug print to confirm data flow
        print(f"{Fore.YELLOW}DEBUG: Found {len(results)} search results.{Style.RESET_ALL}")

        return results
    
    except Exception as e:
        AgentLogger.log("Tool", "search Error", str(e))
        return f"search failed: {str(e)}"
    
     # Format the results
        return "\n".join([f"Source: {r['title']}\nSnippet: {r['body']}" for r in results])
    except Exception as e:
        return f"Search Error: {e}"

    # --- AGENT CLASS ---
class AI_Agent:
    def __init__(self, name, role, model):
        self.name = name
        self.role = role
        self.model = model

    def work(self, task, context=""):
        # STRICT PROMPT to stop "chatting"
        prompt = f"""
        You are {self.name}, a {self.role}.
        
        INPUT CONTEXT:
        {context}
        
        YOUR TASK:
        {task}
        
        INSTRUCTIONS:
        1. Analyze the INPUT CONTEXT immediately.
        2. Do NOT say "I am ready" or "Please provide data".
        3. Perform the task on the available context.
        4. If the context is empty, make a reasonable guess based on your internal knowledge but mention it is a guess.
        """
        AgentLogger.log(self.name, "Thinking", "Processing task...")
        try:
            response = self.model.generate_content(prompt)
            AgentLogger.log(self.name, "Finished", response.text)
            return response.text
        except Exception as e:
            return f"Agent Error: {e}"


# --- MAIN WORKFLOW ---
def run_competitor_intel(target_company):
    # Use the specific model version to avoid 404 errors
    model = genai.GenerativeModel('gemini-2.5-flash') 
    
    display(Markdown(f"# 🚀 Launching Enterprise Intel Agent for: **{target_company}**"))
    print("Beginning multi-agent sequential workflow...\n")

    # STEP 1: SCOUT
    scout = AI_Agent("Scout", "Data Gatherer", model)
    raw_news = web_search_tool(f"Latest strategic news and financial results for {target_company} 2024 2025")
    
    # STEP 2: ANALYST
    analyst = AI_Agent("Analyst", "Strategic Filter", model)
    key_points = analyst.work(
        task="Extract top 3 critical strategic moves. Ignore marketing fluff.",
        context=raw_news
    )

    # STEP 3: REPORTER
    reporter = AI_Agent("Reporter", "Executive Briefing Writer", model)
    final_report = reporter.work(
        task="Write a professional Executive Briefing in Markdown. Include 'Strategic Verdict'.",
        context=key_points
    )

    print("\n✅ Workflow Complete.")
    return final_report

# --- EXECUTION ---
target_company = "NVIDIA" 
report_output = run_competitor_intel(target_company)
display(Markdown(report_output))
        
