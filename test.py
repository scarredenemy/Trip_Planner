from langchain_core.prompts import PromptTemplate

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
llm = ChatGroq(model_name = "llama-3.3-70B-versatile")

inp = input("Enter destination: ")
budget = int(input("Enter budget: "))

prompt = PromptTemplate(
  template=
    "You are a trip-planning agent. find the flight details, price based on the {destination} provided by user in around given {budget}.  Also find the best hotels with prices per night.",

  input_variables = ["destination","budget"]

)

final_prompt = prompt.format(destination = inp, budget=budget)
response = llm.invoke(final_prompt)
print(response.content)
