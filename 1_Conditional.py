from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

#define the state
class QuadState(TypedDict):

    a:int
    b:int
    c:int

    discriminant: float
    root1: float
    root2: float
    result: str

def show_equation(state: QuadState) -> QuadState:

    a = state['a']
    b = state['b']
    c = state['c']

    prompt = f'Show the quadratic equation for the following coefficients a={a}, b={b}, c={c}'

    equation = model.invoke(prompt).content

    print(equation)

    return state

def calculate_discriminant(state: QuadState) -> QuadState:
    a, b, c = state['a'], state['b'], state['c']
    d = b**2 - 4*a*c

    print(d)

    state['discriminant'] = float(d)
    return state

def real_roots(state: QuadState):

    root1 = (-state["b"] + state["discriminant"]**0.5)/(2*state["a"])
    root2 = (-state["b"] - state["discriminant"]**0.5)/(2*state["a"])

    result = f'The roots are {root1} and {root2}'

    return {'result': result}

def repeated_roots(state: QuadState):

    root = (-state["b"])/(2*state["a"])

    result = f'Only repeating root is {root}'

    return {'result': result}

def no_real_roots(state: QuadState):

    result = f'No real roots'

    return {'result': result}

def check_condition(state: QuadState) -> Literal["real_roots", "repeated_roots", "no_real_roots"]:

    if state['discriminant'] > 0:
        return "real_roots"
    elif state['discriminant'] == 0:
        return "repeated_roots"
    else:
        return "no_real_roots"
    
graph = StateGraph(QuadState)

graph.add_node('show_equation' , show_equation)
graph.add_node('calculate_discriminant' , calculate_discriminant)
graph.add_node('real_roots', real_roots)
graph.add_node('repeated_roots', repeated_roots)
graph.add_node('no_real_roots', no_real_roots)


graph.add_edge(START, 'show_equation')
graph.add_edge('show_equation', 'calculate_discriminant')

graph.add_conditional_edges('calculate_discriminant', check_condition)

graph.add_edge('real_roots', END)
graph.add_edge('repeated_roots', END)
graph.add_edge('no_real_roots', END)


workflow = graph.compile()

initial_state = {'a': 1, 'b': -3, 'c': 2}
final_state = workflow.invoke(initial_state)
print(final_state)