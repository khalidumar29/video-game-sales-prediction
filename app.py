import gradio as gr
import pickle
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# load model and encoders
with open('best_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('label_encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)

le_platform = encoders['platform']
le_genre = encoders['genre']
le_publisher = encoders['publisher']

platforms = le_platform.classes_.tolist()
genres = le_genre.classes_.tolist()
publishers = le_publisher.classes_.tolist()

# set default values that exist in data
default_platform = platforms[0] if platforms else "PS2"
default_genre = genres[0] if genres else "Action"
default_publisher = publishers[0] if publishers else "Activision"

def predict_sales(platform, genre, publisher, year, na_sales, eu_sales, jp_sales, other_sales):
    platform_enc = le_platform.transform([platform])[0]
    genre_enc = le_genre.transform([genre])[0]
    
    try:
        publisher_enc = le_publisher.transform([publisher])[0]
    except:
        publisher_enc = 0
    
    years_since = 2024 - year
    popular_na = 1 if na_sales > 0.08 else 0
    
    features = pd.DataFrame([[platform_enc, genre_enc, publisher_enc, year, 
                 na_sales, eu_sales, jp_sales, other_sales, 
                 years_since, popular_na]], 
                 columns=['Platform_Encoded', 'Genre_Encoded', 'Publisher_Encoded', 'Year',
                         'NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales',
                         'Years_Since_Release', 'Popular_in_NA'])
    
    pred = model.predict(features)[0]
    return f"Predicted Global Sales: {pred:.2f} million units"

demo = gr.Interface(
    fn=predict_sales,
    inputs=[
        gr.Dropdown(choices=platforms, label="Platform", value=default_platform),
        gr.Dropdown(choices=genres, label="Genre", value=default_genre),
        gr.Dropdown(choices=publishers, label="Publisher", value=default_publisher),
        gr.Slider(1980, 2024, step=1, label="Year", value=2020),
        gr.Number(label="NA Sales (millions)", value=0.5),
        gr.Number(label="EU Sales (millions)", value=0.3),
        gr.Number(label="JP Sales (millions)", value=0.1),
        gr.Number(label="Other Sales (millions)", value=0.1)
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="Video Game Sales Predictor",
    description="predict global sales for a video game"
)

if __name__ == "__main__":
    demo.launch()
