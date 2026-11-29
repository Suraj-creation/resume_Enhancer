<p align="center">
  <img src="docs/readme/project-art.webp" alt="Paper organizer separating a résumé into editable sections" width="220">
</p>

<h1 align="center">Résumé Enhancer</h1>

<p align="center"><strong>Turn an uploaded résumé into sections you can revise one at a time.</strong></p>

An early Streamlit experiment that extracts text from a résumé PDF, splits it into sections, and passes the extracted text into a Gemini-backed editing flow. SQLite holds the app’s local state.

## How it works

[resume1.py](resume1.py) contains the Streamlit interface, PDF parsing with pdfplumber, section splitting, and database setup.

## Run locally

From the repository root:

~~~bash
python -m pip install -r requirements.txt
python -m streamlit run resume1.py
~~~

Configure the model provider before using generated suggestions. Use an example résumé while testing.

## Author

Author: [Suraj Kumar](https://github.com/Suraj-creation).
