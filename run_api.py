import uvicorn

if __name__ == "__main__":
    # când folosești reload, trebuie import string "module:app"
    uvicorn.run("backend.api:app", host="127.0.0.1", port=8000, reload=True)
