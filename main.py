import os
import sys

def main():
    print("==================================================")
    print("Social Media Sentiment Analysis Pipeline Runner")
    print("==================================================")
    print("1. Generate Synthetic Data")
    print("2. Train ML Model")
    print("3. Launch Streamlit Dashboard")
    print("4. Run Full Pipeline (Data -> Train -> Dashboard)")
    print("==================================================")
    
    try:
        choice = input("Enter your choice (1-4): ")
        
        if choice == '1' or choice == '4':
            print("\n[Running Data Generator...]")
            os.system("python src/data_generator.py")
            
        if choice == '2' or choice == '4':
            print("\n[Running Model Training...]")
            os.system("python src/train_model.py")
            
        if choice == '3' or choice == '4':
            print("\n[Launching Dashboard...]")
            os.system("streamlit run app/app.py")
            
    except KeyboardInterrupt:
        print("\nExiting...")
        sys.exit(0)

if __name__ == "__main__":
    main()
