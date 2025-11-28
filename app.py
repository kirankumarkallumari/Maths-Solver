import streamlit as st
from langchain_groq import ChatGroq
# from langchain_classic.chains import LLMChain 
# from langchain_classic.chains.llm_math.base.LLMMathChain
# from langchain import LLMMathChain
# from langchain_classic.chains import LLMChain
from langchain_classic.chains.llm import LLMChain
# from langchain_classic.chains import LLMMathChain
from langchain_classic.chains.llm_math.base import LLMMathChain
# from langchain_classic.
from langchain_core.prompts import PromptTemplate
from langchain_classic.utilities import WikipediaAPIWrapper
# from langchain_classic.agents.agent_types import AgentType
from langchain_classic.agents.agent_types import AgentType


from langchain_classic.agents import Tool,initialize_agent
from langchain_classic.callbacks import StreamlitCallbackHandler

#set up the streamlit app
st.set_page_config(page_title="Text to Math Problem solver and data search assistant",page_icon="🐺")
st.title("🐺 Text to Math problem solver using gemma")

groq_api_key = st.sidebar.text_input(label="Groq_API_KEY",type="password")

if  not groq_api_key:
    st.info("please add your groq api key to continue")
    st.stop()

llm = ChatGroq(model_name = "llama-3.3-70b-versatile",groq_api_key=groq_api_key)


## initializing tools 
wikipedia_wrapper = WikipediaAPIWrapper()
wikipedia_tool = Tool(
    name="Wikipedia",
    func=wikipedia_wrapper.run ,
    description = "A tool for searching the internet to find the various information on the topics that is asked"

)

# initialize the math tool
math_chain = LLMMathChain.from_llm(llm=llm)
calculator = Tool(
    name="Calculator",
    func=math_chain.run ,
    description="A tool for answering math relating questions. Only input mathematical expressions need to be provided"
)

prompt = """
You are a agent tasked for solving user's mathematical questions. Logically arrive at the solution and provide a detailed explanations and display it point wise for the question below
Question: {question}
Answer:
 """

prompt_template = PromptTemplate(
    input_variables=['question'],template=prompt
)
#Combine all the tools into chain
chain = LLMChain(llm=llm,prompt=prompt_template)

reasoning_tool=Tool(
    name="reasoning_tool",
    func = chain.run ,
    description="A tool for answering logic based and reasoning questions."
  )

#initailize the agents
assistant_agent = initialize_agent(
    tools=[wikipedia_tool,calculator,reasoning_tool],
    llm=llm,
    agent= AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    handle_parsing_error = True
 ) 

if "messages" not in st.session_state:
    st.session_state["messages"]=[
        {"role":"assistant","content":"Hi, i am a math chatbot who can answer all your maths questions"}
    ]


for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg['content'])


## function to generate the response
# def generate_response(question):
#     response = assistant_agent.invoke({'input':question})
#     return response

#lets start the interaction 
question = st.text_area("Enter your question: ")
if st.button("Find my answer"):
    if question:
        with st.spinner("Generate response..."):
            st.session_state.messages.append({"role":"user","content":question})
            st.chat_message("user").write(question)

            st_cb = StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
            response = assistant_agent.run(st.session_state.messages,callbacks=[st_cb])

            st.session_state.messages.append({'role':'assistant','content':response})
            st.write('### Response:')
            st.success(response)
    