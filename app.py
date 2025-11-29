from adk import ADK, Page
from web.index import home_page

app = ADK()

@app.route("/")
def index():
    return Page(home_page())

if __name__ == "__main__":
    app.run()
