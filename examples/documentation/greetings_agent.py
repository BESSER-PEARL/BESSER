"""The agent of the agent example: it greets the user and asks how they are."""

from besser.BUML.metamodel.state_machine import Body, ConfigProperty
from besser.BUML.metamodel.state_machine.agent import Agent, AgentSession

agent = Agent('Greetings_Agent')

agent.add_property(ConfigProperty('websocket_platform', 'websocket.host', 'localhost'))
agent.add_property(ConfigProperty('websocket_platform', 'websocket.port', 8765))
agent.add_property(ConfigProperty('websocket_platform', 'streamlit.host', 'localhost'))
agent.add_property(ConfigProperty('websocket_platform', 'streamlit.port', 5000))
agent.add_property(ConfigProperty('nlp', 'nlp.language', 'en'))
agent.add_property(ConfigProperty('nlp', 'nlp.region', 'US'))
agent.add_property(ConfigProperty('nlp', 'nlp.timezone', 'Europe/Madrid'))
agent.add_property(ConfigProperty('nlp', 'nlp.pre_processing', True))
agent.add_property(ConfigProperty('nlp', 'nlp.intent_threshold', 0.4))

# INTENTS
hello_intent = agent.new_intent('hello_intent', [
    'Hi',
    'Hello',
    'Howdy',
])
good_intent = agent.new_intent('good_intent', [
    'Good',
    'Fine',
    'I m alright',
])
bad_intent = agent.new_intent('bad_intent', [
    'Bad',
    'Not so good',
    'Could be better',
])

# STATES
initial_state = agent.new_state('initial_state', initial=True)
hello_state = agent.new_state('hello_state')
good_state = agent.new_state('good_state')
bad_state = agent.new_state('bad_state')

# initial_state: waits for a greeting
initial_state.when_intent_matched(hello_intent).go_to(hello_state)


# hello_state
def hello_body(session: AgentSession):
    session.reply('Hi!')
    session.reply('How are you?')


hello_state.set_body(Body('hello_body', hello_body))
hello_state.when_intent_matched(good_intent).go_to(good_state)
hello_state.when_intent_matched(bad_intent).go_to(bad_state)


# good_state
def good_body(session: AgentSession):
    session.reply('I am glad to hear that!')


good_state.set_body(Body('good_body', good_body))
good_state.go_to(initial_state)


# bad_state
def bad_body(session: AgentSession):
    session.reply('I m sorry to hear that...')


bad_state.set_body(Body('bad_body', bad_body))
bad_state.go_to(initial_state)
