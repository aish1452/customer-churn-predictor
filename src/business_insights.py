def print_business_insights():
    print("\n=============================================")
    print("      CUSTOMER CHURN BUSINESS INSIGHTS      ")
    print("=============================================\n")
    
    print("1. Which customers are most likely to churn?")
    print("   - New Customers: Customers with low tenure (especially Month-to-Month contracts).")
    print("   - High Monthly Charges: Customers paying significantly higher monthly fees without clear value retention.")
    print("   - Lack of Tech Support: Customers without bundled services like TechSupport are more vulnerable to leaving.")
    print("   - Fiber Optic Users: Fiber Optic internet is associated with higher churn compared to DSL (possibly due to cost or reliability).")
    print("\n")
    
    print("2. Recommended Retention Strategies:")
    print("   - Contract Upgrades: Incentivize month-to-month customers to switch to 1-year or 2-year contracts by offering discounts.")
    print("   - Early Engagement: Focus heavily on onboarding and satisfaction within the first 12 months, as this group is at the highest risk.")
    print("   - Service Bundling: Sell add-ons like Tech Support at discounted rates to Fiber Optic or high-paying customers.")
    print("   - Targeted Discounts: For those flagged by the model as 'High Risk', offer targeted promotional discounts before they cancel.")
    print("\n=============================================\n")

if __name__ == "__main__":
    print_business_insights()
