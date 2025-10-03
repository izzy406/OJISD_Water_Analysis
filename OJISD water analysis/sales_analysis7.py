import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# 1️⃣ Load CSV
df = pd.read_csv("ojisd_water.csv")

# 2️⃣ Ensure months are in correct order
month_order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
df["Month"] = pd.Categorical(df["Month"], categories=month_order, ordered=True)
df = df.sort_values("Month")

# 3️⃣ Summary statistics
print("Summary of monthly revenue and bottles sold:")
print(df.describe())

# 4️⃣ Profit calculation per month
df["Profit"] = df["Revenue"] - (df["Cost_of_Goods"] + df["Expenses"])
print("\nMonthly Profit:")
print(df[["Month", "Profit"]])

# 5️⃣ Total yearly profit
print("\nTotal Yearly Profit: $", df["Profit"].sum())

# 6️⃣ Outstanding credit
df["Outstanding"] = df["Revenue"] - df["Cash_Collected"]
print("\nTotal Outstanding Credit for the Year: $", df["Outstanding"].sum())

# Months with outstanding credit
months_with_outstanding = df[df["Outstanding"] > 0][["Month", "Outstanding"]]
print("\nMonths with Outstanding Credit:")
print(months_with_outstanding)

# 7️⃣ Profit chart (line + bar)
plt.figure(figsize=(10,5))
plt.plot(df["Month"], df["Profit"], marker="o", color="green", label="Profit Line")
plt.bar(df["Month"], df["Profit"], color="skyblue", alpha=0.5, label="Profit Bar")
plt.title("OJISD Water: Monthly Profit")
plt.xlabel("Month")
plt.ylabel("Profit ($)")
plt.grid(True)
plt.legend()
plt.show()

# 8️⃣ Best months
best_revenue = df.loc[df['Revenue'].idxmax()]
best_profit = df.loc[df['Profit'].idxmax()]
print(f"\nBest revenue month: {best_revenue['Month']} (${best_revenue['Revenue']})")
print(f"Best profit month: {best_profit['Month']} (${best_profit['Profit']})")

# 9️⃣ Yearly totals
print("\nYearly Totals:")
print(df[["Revenue","Cost_of_Goods","Expenses","Profit","Cash_Collected","Outstanding"]].sum())

# 🔟 Revenue Prediction Model
X = df[["Bottles_Sold"]]
y = df["Revenue"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("\n🔮 Revenue Prediction Model:")
print("Test set predictions:", predictions)
print("Mean Squared Error:", mean_squared_error(y_test, predictions))
print("Model Coefficient (slope):", model.coef_[0])
print("Model Intercept:", model.intercept_)

# 1️⃣1️⃣ Prediction for custom number of bottles & price
def predict_revenue_custom_price(bottles_sold, new_price_per_bottle):
    """
    Predict revenue if bottles are sold at a new price
    """
    # Ensure input is a DataFrame
    df_bottles = pd.DataFrame(bottles_sold, columns=["Bottles_Sold"])
    
    # Original prediction
    predicted_revenue = model.predict(df_bottles)
    
    # Scale revenue to new price
    original_price = model.coef_[0]  # slope = original price per bottle
    adjusted_revenue = predicted_revenue * (new_price_per_bottle / original_price)
    
    return adjusted_revenue

# Example usage
future_bottles = [[1000], [1200], [1500]]
new_price = 2.5  # $2.50 per bottle
adjusted_revenue = predict_revenue_custom_price(future_bottles, new_price)

for bottles, revenue in zip([1000, 1200, 1500], adjusted_revenue):
    print(f"\nPredicted revenue if you sell {bottles} bottles at ${new_price:.2f} each: ${revenue[0]:.2f}")

# 1️⃣2️⃣ Revenue Prediction Chart
plt.figure(figsize=(8,5))
plt.scatter(X, y, color="blue", label="Actual Data")
plt.plot(X, model.predict(X), color="red", linewidth=2, label="Regression Line")
plt.title("OJISD Water: Revenue Prediction (Bottles Sold vs Revenue)")
plt.xlabel("Bottles Sold")
plt.ylabel("Revenue ($)")
plt.legend()
plt.grid(True)
plt.show()
