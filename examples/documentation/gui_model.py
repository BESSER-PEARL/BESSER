"""The simple GUI model of the GUI metamodel page: one screen with a text and a button."""

from besser.BUML.metamodel.gui import Button, ButtonActionType, ButtonType, GUIModel, Module, Screen, Text

text = Text(name="welcomeText", content="Welcome to MyApp")
button = Button(name="submitBtn", description="Submit the form", label="Submit",
                buttonType=ButtonType.RaisedButton, actionType=ButtonActionType.SubmitForm)
screen = Screen(name="MainScreen", description="The first screen", view_elements={text, button},
                is_main_page=True)
module = Module(name="MainModule", screens={screen})
gui_model = GUIModel(name="MyApp", package="com.example.myapp", versionCode="1", versionName="1.0",
                     modules={module}, description="A simple application")
