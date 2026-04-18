from SmartApi import SmartConnect
import pyotp
import pandas as pd
from datetime import datetime, timedelta
import time

# --- CONFIGURATION & CREDENTIALS ---
API_KEY = "E5foYdNY"
CLIENT_ID = "S56245410"
PASSWORD = "0823"
TOTP_SECRET = "DKNUOKULIJYMUU4C4FG4IWRGW4" # The secret key from enabling TOTP

def get_angel_session():
    """Logs in and returns a valid SmartApi session object."""
    smartApi = SmartConnect(api_key=API_KEY)
    try:
        # Generate TOTP automatically
        totp = pyotp.TOTP(TOTP_SECRET).now()
        data = smartApi.generateSession(CLIENT_ID, PASSWORD, totp)
        
        if data['status']:
            print("✅ Login Successful!")
            return smartApi
        else:
            print(f"❌ Login Failed: {data.get('message')}")
            return None
    except Exception as e:
        print(f"❗ Error during login: {e}")
        return None

def download_2_year_nifty(smartApi):
    """Downloads -year Nifty data in 12 monthly chunks."""
    all_data = []
    
    # Nifty 50 Token is 99926000
    SYMBOL_TOKEN = "99926000" 
    
    print("🚀 Starting 2-Year Download...")
    
    for i in range(24):
        # Calculate 30-day windows
        to_date = datetime.now() - timedelta(days=i*30)
        from_date = to_date - timedelta(days=30)
        
        params = {
            "exchange": "NSE",
            "symboltoken": SYMBOL_TOKEN,
            "interval": "THREE_MINUTE",
            "fromdate": from_date.strftime("%Y-%m-%d %H:%M"),
            "todate": to_date.strftime("%Y-%m-%d %H:%M")
        }
        
        print(f"📅 Chunk {i+1}/24: {from_date.date()} to {to_date.date()}")
        
        response = smartApi.getCandleData(params)
        
        if response.get("status") and response.get("data"):
            all_data.extend(response["data"])
        else:
            print(f"⚠️ Error in chunk: {response.get('message')}")
        
        # Sleep to respect API rate limits (3 requests per second)
        time.sleep(1)

    # Process and Save
    df = pd.DataFrame(all_data, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df = df.drop_duplicates(subset=['timestamp']).sort_values('timestamp')
    
    # Save for AI Brain
    filename = "nifty_2_year_data.csv"
    df.to_csv(filename, index=False)
    print(f"🏁 DONE! Total Rows: {len(df)}. Saved to {filename}")

if __name__ == "__main__":
    session = get_angel_session()
    if session:
        download_2_year_nifty(session)