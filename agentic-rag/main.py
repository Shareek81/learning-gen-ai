from dotenv import load_dotenv
from preventssherror import prevent_ssl_error
from graph.graph import app

load_dotenv()
prevent_ssl_error()


if __name__ == "__main__":
    res = app.invoke({
        "question": "who is kamal shareek"
    })
    print("----ANSWER----")
    print(res["generation"])
    print("--------------")