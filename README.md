 # Employee Policy Assistant: RAG and Model Evaluation
This project evaluates whether document retrieval improves the answer quality of a Small Language Model (SLM) on employee-policy questions. It compares three configurations using a fictional policy collection from Apex Technologies Pvt. Ltd.:
1. SLM alone
2. SLM with Retrieval-Augmented Generation (RAG)
3. Large Language Model (LLM) alone
The experiment covers direct facts, procedures, exceptions, multi-passage questions, and questions that cannot be answered from the provided policies.
> **Educational use only:** All policies and evaluation questions are fictional. The content is not legal advice or an actual employee handbook.
## Repository Contents
```text
Employee_Policy_Assistant_RAG_Policies/
  SYN-01_Leave_Policy.txt
  SYN-02_Code_of_Conduct.txt
  SYN-03_Performance_Management.txt
  SYN-04_Attendance_Policy.txt
  SYN-05_Password_Information_Classification.txt
  SYN-06_Data_Backup.txt
  SYN-07_Software_Installation.txt
  SYN-08_Incident_Response.txt
  SYN-09_Data_Protection.txt
  SYN-10_Expense_Reimbursement.txt
  SYN-11_Travel_Accommodation.txt
  SYN-12_Budget_Invoice_Payment.txt
Employee_Policy_RAG_Evaluation_Dataset/
  evaluation_questions.csv
  evaluation_questions.jsonl
  README_Evaluation_Instructions.txt
Shanmukha_Guggilam_RAG_Mini_Usecase.ipynb
```
## Dataset
The evaluation dataset contains 57 questions:
- 12 development questions for retrieval and prompt tuning
- 45 held-out test questions
Each record includes:
- A question ID and split
- Question type
- The question
- A verified reference answer
- Supporting policy source IDs
- Answerability
Use the development split only for tuning. Keep the held-out test set sealed until the model configuration is final.
## Method
The notebook:
1. Loads and validates the 12 policy documents.
2. Splits documents into chunks.
3. Generates embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
4. Retrieves relevant chunks using semantic search.
5. Generates answers with `Qwen/Qwen2.5-0.5B-Instruct` for the SLM configurations.
6. Evaluates the SLM, SLM + RAG, and hosted LLM configurations against the same questions.
7. Measures correctness, abstention, unsupported answers, latency, document retrieval, and source recall.
For RAG runs, index only the 12 synthetic policy documents. Never add evaluation questions or reference answers to the retrieval index.
## Running the Notebook
The notebook is designed for a Jupyter or Google Colab environment.
1. Open `Shanmukha_Guggilam_RAG_Mini_Usecase.ipynb`.
2. Install the required packages when prompted in the setup cell.
3. Upload or place the policy and evaluation dataset folders in the notebook environment.
4. Configure any external model credentials required by the hosted-LLM cell.
5. Run the notebook from top to bottom.
The notebook installs or imports the main dependencies used for the experiment, including NumPy, pandas, scikit-learn, matplotlib, Sentence Transformers, Transformers, Accelerate, PyTorch, and Requests.
## Evaluation Principles
- Tune retrieval, chunking, and prompts only with the development split.
- Evaluate all configurations with comparable instructions.
- Report retrieved source IDs separately from generated answers.
- Measure answer accuracy and correct abstention independently.
- For unanswerable questions, the expected response is that the policy collection does not specify the information.
- Do not invent facts that are absent from the policy documents.
## Key Experimental Results
The notebook reports the following example results for the evaluated configurations:
| Metric | SLM alone | SLM + RAG | LLM alone |
|---|---:|---:|---:|
| Raw accuracy | 2.50% | 55.00% | 12.50% |
| Answerable accuracy | 3.12% | 68.75% | 15.63% |
| Correct abstention rate | 37.50% | 37.50% | 100.00% |
| Unsupported-answer rate | 50.00% | 62.50% | 0.00% |
| Overall task success | 10.00% | 62.50% | 32.50% |
| Average response latency | 1.932 s | 0.920 s | 5.131 s |
The notebook also reports a document-level Hit Rate@5 and Mean Recall@5 of 100% for answerable questions. These retrieval results show that the expected policy document was retrieved, while separate generation metrics identify whether the final answer was accurate and reliable.
