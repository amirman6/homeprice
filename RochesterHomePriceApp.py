# -*- coding: utf-8 -*-
"""
Created on Mon May 16 15:19:05 2022

@author: T430s
"""
import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
from PIL import Image
from streamlit_option_menu import option_menu

st.write("""
##### Rochester, NY Region Home Price Prediction and Analysis App 
(data used for training is as of 2027)
--- by A. Maharjan 
""")
image = Image.open('home.jpg') # if errors, make sure to convert any image to jpg eg using online help
st.image(image)


selected = option_menu(
    menu_title= None,
    options= ["Home Price Prediction","Price and Tax Analytics","Correlation Plot"],
    menu_icon = "cast",
    #default_index = 0,
    orientation= "horizontal",
    styles = {
        "nav-link":{"font-size":"14px","text-align":"center"},
        "nav-link-selected": {"background-color":"green"}
        }
    
    )




   
    

if selected == "Home Price Prediction":
    st.write('(Choose the variables from the  LEFT SIDE BAR)')
    # loading the saved model for Home Price(random forest model was used)
    #df_data = pickle.load(open('df_data','rb'))
    model_price = pickle.load(open('model_price','rb'))
    model_tax = pickle.load(open('model_tax','rb'))
    

    
    #st.write('---')

    # Sidebar
    # Header of Specify Input Parameters
    st.sidebar.header('Specify Input Parameters')
   # st.sidebar.write('---')

    #st.sidebar.header('District')
    District = st.sidebar.selectbox('Select the district',(' ','brighton', 'chili', 'East Rochester', 'Fairport', 'gates',
           'greece', 'henrietta', 'penfield', 'pittsford', 'Rochester City',
           'Spencerport', 'webster'))
    
    #st.sidebar.write('---')
    
    #st.sidebar.header('Bedroom')
    Bedroom = st.sidebar.slider('Choose the no. of bedroom',1,6,step = 1)
    
    #st.sidebar.write('---')
    
  
    Bathroom = st.sidebar.slider('Choose the no. of bathroom,',1.0,6.5,step = 0.5)
    st.sidebar.write('(Note that 0.5 means half bathroom)')
    
    #st.sidebar.write('---')
    
    #st.sidebar.header('Area')
    Area = st.sidebar.number_input('Choose the Area (sq.feet)',step = 1)
   
    
    #st.sidebar.write('---')
    Stories = st.sidebar.number_input('How many stories?',step = 1)
    Garage_size = st.sidebar.number_input('Garage Size?',step = 1)
    
    Age = st.sidebar.number_input('How Old is the Home?',step = 1)
    
    #st.sidebar.write('---')


    data = {'District': District,
                'Bedroom': Bedroom,
                'Bathroom': Bathroom,
                'Area': Area,
                'Stories': Stories,
                'Garaze size': Garage_size,
                'Age': Age,
                }
    features_price = pd.DataFrame(data, index=[0])
    
    
    



    
    
    # for monte-carlo simulations and prediction 
    
    if  st.button('Predict'):
        st.write('Selected Features')
        st.dataframe(features_price,hide_index=True)
        st.write('-----')
        
        if (Bedroom <=0):
            st.write('Enter the bedroom')
        elif (District == ' '):
            st.write('Choose the district')
        
           
        elif (Bathroom <=0):
            st.write('Enter the bathroom correctly')
        elif (Area <=0):
            st.write('Enter the area correctly')  
        elif (Stories <=0):
            st.write('Enter How many stories correctly')
        elif (Garage_size <=0):
            st.write('Enter the garage size correctly')
        elif (Age <0): 
            st.write('Enter the Age correctly')
        
        else:
            X_new = pd.DataFrame([[District,Bedroom,Bathroom,Area,Stories,Garage_size,Age]],
                                 columns=['District', 'Bedroom', 'Bathroom', 'Area', 'Stories',
                                        'Garage size','Age'])
            
            sample = X_new.iloc[0]
            n_simulations = 10000
            test_mean_area = sample['Area'] # exam3 is the most influncer/important feature
            test_area_std = test_mean_area * 0.1  # 10% standard deviation
            test_mean_age = sample['Age'] # exam2 is the 2nd most influncer/important feature
            test_age_std = test_mean_age * 0.1  # 10% standard deviation
           
            
            simulated_samples = pd.DataFrame([sample.copy() for _ in range(n_simulations)]) # randomly chooses 5000 points from the sample data
            simulated_samples['Area'] = np.random.normal(test_mean_area, test_area_std, n_simulations) # brings slight variation in Exam3 based on hte std choosen.
            simulated_samples['Age'] = np.random.normal(test_mean_age, test_age_std, n_simulations) # brings slight variation in Exam3 based on hte std choosen.
        
            # returns normally distributed list of data
            
            # price prediction
            predictions_price = model_price.predict(simulated_samples) # stacking with ridgeCV as final_estimator provides better among three so far.
            avg_price = np.round(np.mean(predictions_price),1)
            standard_deviation_price = np.round(np.std(predictions_price),1)
            #print ('The average predicted final exam score is:', avg_score,"+/-", standard_deviation )
            
            # Tax prediction
            predictions_tax = model_tax.predict(simulated_samples) # stacking with ridgeCV as final_estimator provides better among three so far.
            avg_tax = np.round(np.mean(predictions_tax),1)
            standard_deviation_tax = np.round(np.std(predictions_tax),1)

            # results output
            st.write('Estimated Predicted Home Price is: $', avg_price, '+/-',standard_deviation_price)
            st.write('Estimated Predicted Tax on this Home is: $', avg_tax, '+/-',standard_deviation_tax)
            
            fig,ax = plt.subplots()
            plt.hist(predictions_price, bins=20, edgecolor='k', alpha=0.7)
            plt.title('Monte Carlo Simulation of Price Prediction')
            plt.xlabel('Predicted Home Price')
            plt.ylabel('Frequency')
            plt.axvline(np.median(predictions_price), color='red', linestyle='dashed', linewidth=2, label='Median Prediction')
            plt.axvline(np.mean(predictions_price), color='blue', linestyle='dashed', linewidth=2, label='Mean Prediction')
            plt.legend()
            #plt.show()
            st.pyplot(fig)
            st.write("""
            ##### See below which features affect the Home Price the most
            """)
            image_importance = Image.open('HomePrice_feature_importance.jpg') # if errors, make sure to convert any image to jpg eg using online help
            st.image(image_importance)
        
        
    


if selected == "Price and Tax Analytics":
    df= pickle.load(open('df','rb'))
    st.write('Analytics by District: Specify District')
    district = st.selectbox('Select District for Analytics', (' ','brighton', 'chili', 'East Rochester', 'Fairport', 'gates',
           'greece', 'henrietta', 'penfield', 'pittsford', 'Rochester City','Spencerport', 'webster'))
    if st.button('Press for Home Price Distribution for the above selected district'):
        df_district = df[df.District == district]
        fig,ax = plt.subplots()
        plt.hist(df_district.Price, bins=20, edgecolor='k', alpha=0.7)
        plt.title('Histogram of Home Price Distribution')
        plt.xlabel('Home Price')
        plt.ylabel('Frequency')
        plt.axvline(np.median(df_district.Price), color='red', linestyle='dashed', linewidth=2, label='Median Prediction')
        plt.axvline(np.mean(df_district.Price), color='blue', linestyle='dashed', linewidth=2, label='Mean Prediction')
        plt.legend()
        #plt.show()
        st.pyplot(fig)
        # 5 point details
        #st.write(df_district.describe())
        
 
 
    #if st.button('Tax distribution for the above selected district'):
        #df_district = df[df.District == district]
        fig,ax = plt.subplots()
        plt.hist(df_district.Tax, bins=20, edgecolor='k', alpha=0.7)
        plt.title('Histogram of Tax Distribution')
        plt.xlabel('Tax')
        plt.ylabel('Frequency')
        plt.axvline(np.median(df_district.Tax), color='red', linestyle='dashed', linewidth=2, label='Median Prediction')
        plt.axvline(np.mean(df_district.Tax), color='blue', linestyle='dashed', linewidth=2, label='Mean Prediction')
        plt.legend()
        #plt.show()
        st.pyplot(fig)
        # 5 point details
        st.write(df_district.describe())
        
    st.write('-----')
        
    # summary sns box plot for all district
    st.write('Overall Price Distribution')
    if st.button('Press for Price Distribution by District'):
        fig,ax = plt.subplots()
        
        ax = sns.boxplot(x='District',y='Price',data=df,hue='District')
        ax.set_title('Overall Price Distribution by District')
        ax.set_xticklabels(ax.get_xticklabels(),rotation=90)
        st.pyplot(fig)
        
      
    #if st.button('Overall Price Distribution(Histogram)'):
        fig,ax = plt.subplots()
        sns.histplot(x='Price',data=df,kde=True)
        ax.set_title('Overall Price Distribution')
        st.pyplot(fig)
        st.write(df.Price.describe())
    st.write('----')    
    st.write('Overall Tax Distribution')
    if st.button('Press for Tax Distribution by District'):
        fig,ax = plt.subplots()
        ax = sns.boxplot(x='District',y='Tax',data=df,hue='District')
        ax.set_title('Overall Tax Distribution by District')
        ax.set_xticklabels(ax.get_xticklabels(),rotation=90)
        st.pyplot(fig)
        
    #if st.button('Overall Tax Distribution(Histogram)'):
        fig,ax = plt.subplots()
        sns.histplot(x='Tax',data=df,kde=True)
        ax.set_title('Overall Tax Distribution')
        st.pyplot(fig)
        st.write(df.Tax.describe())
   
      
               
 
        
if selected == "Correlation Plot":
    st.write('Correlation: See How Price and Tax are related to other variables ')
    if st.button('Press for Pair/Correlation Plot'):
        df= pickle.load(open('df','rb'))
        fig,ax = plt.subplots()
        grid1 = sns.pairplot(df,x_vars = ['Bedroom', 'Bathroom', 'Area'],
                 y_vars=['Price'], kind='reg', plot_kws={'line_kws':{'color':'red'}})
        
        #fig = plt.figure(figsize=(12,8)) 
        st.pyplot(grid1.fig)
        
        grid2 = sns.pairplot(df,x_vars = ['Stories','Garage size', 'Tax','Age'],
                 y_vars=['Price'], kind='reg', plot_kws={'line_kws':{'color':'red'}})
        
        #fig = plt.figure(figsize=(12,8)) 
        st.pyplot(grid2.fig)
        
        
        
    st.write('-----')    
        
        # correlation heat map
        
    if st.button('Press for Correletion HeatMap Plot'): 
        df= pickle.load(open('df','rb'))
        df_corr = df.drop(['District','Year_built'],axis=1)
        fig,ax = plt.subplots()
        sns.heatmap(
        df_corr.corr(),
        annot=True,        # Display correlation values inside cells
        fmt=".2f",         # Round values to 2 decimal places
        cmap="coolwarm",   # Diverging palette (blue = negative, red = positive)
        vmin=-1, vmax=1,   # Anchor colormap scale from -1 to 1
        center=0,          # Center the neutral color at 0
        square=True,       # Make cells square-shaped
        linewidths=0.5) # Add thin lines between cells)
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        st.pyplot(fig)
         
   
                
    
        
        
       




    


    

     
       




