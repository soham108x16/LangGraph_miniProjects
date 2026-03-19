from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from typing import TypedDict
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)   

#define the state of the blog
class BlogState(TypedDict):

    title : str
    content : str
    outline : str

#create outline node
def create_outline(state: BlogState) -> BlogState:
    title = state['title']
    
    prompt = f'Generate a detailed outline for a blog on the topic - {title}'
    
    state['outline'] = model.invoke(prompt).content

    return state

#create blog node
def create_blog(state: BlogState) -> BlogState:
    title = state['title']
    outline = state['outline']

    prompt = f'Write a detailed blog on the title - {title} using the follwing outline \n {outline} in 4 paragraphs'

    state['content'] = model.invoke(prompt).content

    return state


graph = StateGraph(BlogState)

#add nodes to graph
graph.add_node('create_outline', create_outline)
graph.add_node('create_blog', create_blog)

#add edges to graph(Sequential Workflow)
graph.add_edge(START, 'create_outline')
graph.add_edge('create_outline', 'create_blog')
graph.add_edge('create_blog', END)

workflow = graph.compile()

#implement workflow
initial_state = {'title': "The future of AI in healthcare"}

final_state = workflow.invoke(initial_state)

print(final_state['content'])