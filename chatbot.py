import pandas as pd
import nltk
import re
from nltk.tokenize import word_tokenize

# Download tokenizer (runs only first time)
nltk.download('punkt')
nltk.download('punkt_tab')

# Load dataset
data = pd.read_excel("placements_dataset.csv.xlsx")

print("AI Placement Chatbot Ready!")
print("Ask placement questions. Type 'exit' to stop.\n")

while True:

    question = input("Ask a placement question: ").lower()

    if question == "exit":
        print("Goodbye!")
        break

    # Tokenize question
    tokens = word_tokenize(question)

    # Highest package query
    if "highest" in tokens or "max" in tokens:
        max_ctc = data["CTC"].max()
        company = data[data["CTC"] == max_ctc]["Company"].iloc[0]

        print("\nHighest Package:", max_ctc, "LPA")
        print("Company:", company)
        print()

    # Salary based query
    elif "lpa" in tokens or "package" in tokens:

        numbers = re.findall(r'\d+', question)

        if numbers:
            value = int(numbers[0])

            result = data[data["CTC"] >= value]["Company"]

            print("\nCompanies offering >=", value, "LPA:")
            print(result.tolist())
            print()

        else:
            print("Please specify package amount.\n")

    # CGPA query
    elif "cgpa" in tokens:

        numbers = re.findall(r'\d+\.?\d*', question)

        if numbers:
            cgpa = float(numbers[0])

            result = data[data["CGPA"] <= cgpa]["Company"]

            print("\nCompanies allowing CGPA >=", cgpa)
            print(result.tolist())
            print()

        else:
            print("Please specify CGPA value.\n")

    # Internship query
    elif "intern" in tokens or "internship" in tokens:

        result = data[data["Role"] == "INTERN"]["Company"]

        print("\nCompanies offering internships:")
        print(result.tolist())
        print()

    else:
        print("\nSorry, I didn't understand that question.\n") 