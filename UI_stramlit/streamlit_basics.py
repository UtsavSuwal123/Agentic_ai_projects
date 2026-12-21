import streamlit as st

st.title("Hello Batch 18 Class!")

st.header("UI Class")
st.subheader("This is a sub header")

st.markdown("""
### This is markdown Text
- This is bullet point 1
- This is bullet point 2
- This is **bold** text
""")

st.text("Once upon a time there was a thirsty crow. It was very hot and the crow was looking for water. It")

st.success("You are successfully logged in!")

st.warning("Your password will expire in 5 days!")

st.info("This is an information message!")

st.error("Invalid username or password!")

is_checked = st.checkbox("I agree to the terms and conditions")
if is_checked:
    st.write("You have agreed to the terms and conditions.")
else:
    st.write("You have not agreed to the terms and conditions.")

selected_gender = st.radio(
    "Select your gender",
    ["Male", "Female", "Other"],
    key="gender_radio",
    horizontal=True,
)

if selected_gender == "Male":
    st.write("You have selected Male.")
elif selected_gender == "Female":
    st.write("You have selected Female.")
else:
    st.write("You have selected Other.")

st.selectbox("Select your country",["USA","Canda","UK","Nepal"])
selected_nation = st.selectbox("Select your country", ["USA", "Canada", "UK", "Australia"])
st.write(f"You have selected {selected_nation} as your country.")

selected_languages = st.multiselect("Select your preferred programming languages", ["Python", "Java", "C++", "JavaScript"])
st.write(f"You have selected {', '.join(selected_languages)} as your preferred programming languages.")
predict_btn = st.button("Predict")
if predict_btn:
    # prediction logic goes here
    st.write("Model Prediction: Predicted class is Setosa.")

user_name = st.text_input("Enter your name")
st.write(f"Hello, {user_name}!")

description = st.text_area("Enter a brief description about yourself ")

st.slider("Select level of satisfaction",1,100,4,step=2)

st.sidebar.title("Navigation Items")
st.sidebar.header("This is a header of sidebar")

from PIL import Image

img = Image.open(r"C:\Users\user\Downloads\your_image.png")
st.image(img, width=300)