import utils.net
import utils.clients
import utils.http_session
import utils.transport
import utils.session
import os
import uvicorn
from dotenv import load_dotenv

load_dotenv()

if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("opentokens.app:app", host=host, port=port, reload=True)
