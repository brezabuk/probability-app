import streamlit as st
import datetime
import pandas as pd
from probability_estimator import ProbabilityEstimator
from calculate import calculate_probability

def main():
    # Custom CSS for mobile-friendly design
    st.markdown("""
        <style>
            .stButton button {
                width: 100%;
                height: 50px;
                margin: 10px 0;
            }
            .block-container {
                padding: 1rem;
            }
            input, textarea {
                font-size: 16px !important;
            }
            .st-emotion-cache-10trblm {
                text-align: center;
            }
            div[data-testid="stExpander"] {
                border: 1px solid #ddd;
                border-radius: 8px;
                margin: 10px 0;
            }
            .st-emotion-cache-1kyxreq {
                justify-content: center;
            }
            .custom-info {
                background-color: #f0f2f6;
                padding: 1rem;
                border-radius: 8px;
                margin: 10px 0;
            }
        </style>
    """, unsafe_allow_html=True)

    st.title("📊 Event Probability Estimator")
    
    # Initialize session state for storing estimator
    if 'estimator' not in st.session_state:
        st.session_state.estimator = ProbabilityEstimator()
    
    # Create tabs for better mobile organization
    tab1, tab2 = st.tabs(["📝 Input", "📈 Model Info"])
    
    with tab1:
        with st.form("event_form"):
            # Location input with example
            st.markdown("##### 📍 Location")
            location = st.text_input("", 
                placeholder="e.g., Downtown Conference Center",
                help="Where will the event take place?")
            
            # Time input with date picker and time input
            st.markdown("##### 🕒 Date and Time")
            col1, col2 = st.columns([0.6, 0.4])
            with col1:
                date = st.date_input("Select Date", value=datetime.datetime.now())
            with col2:
                time_input = st.time_input("Select Time", value=datetime.time(9, 0))
            time = f"{date} {time_input}"
            
            # Context input with example
            st.markdown("##### 📝 Event Context")
            context = st.text_area("", 
                placeholder="e.g., Annual technology conference with 500 attendees",
                help="Describe your event's context and details")
            
            # Other factors input
            st.markdown("##### ℹ️ Additional Factors")
            other_factors = st.text_area("", 
                placeholder="e.g., Similar events have 80% attendance rate",
                help="Any other relevant information that might affect probability")
            
            # Submit button
            submit = st.form_submit_button("Calculate Probability", 
                use_container_width=True)

        if submit and any([location, time, context, other_factors]):
            probability, confidence_interval, model_contributions = calculate_probability(
                location, time, context, other_factors
            )
            
            if probability is not None:
                # Results in a card-like container
                st.markdown("### 📊 Results")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Probability", f"{probability:.1%}")
                with col2:
                    interval_width = confidence_interval[1] - confidence_interval[0]
                    confidence = "High" if interval_width < 0.2 else "Medium" if interval_width < 0.4 else "Low"
                    st.metric("Confidence", confidence)
                
                # Confidence interval in expandable section
                with st.expander("View Details"):
                    st.write(f"95% Confidence Interval: {confidence_interval[0]:.1%} to {confidence_interval[1]:.1%}")
                    
                    # Model contributions as a clean chart
                    st.write("\n##### Model Predictions")
                    chart_data = pd.DataFrame(
                        list(model_contributions.values()),
                        index=list(model_contributions.keys()),
                        columns=['Probability']
                    )
                    st.bar_chart(chart_data)
                
                # Feedback section
                st.markdown("### ✍️ Provide Feedback")
                st.write("Help improve our predictions by providing the actual probability:")
                feedback_col1, feedback_col2 = st.columns([0.7, 0.3])
                with feedback_col1:
                    actual_prob = st.slider("Actual Probability", 0.0, 1.0, probability, 0.01)
                with feedback_col2:
                    if st.button("Submit Feedback", use_container_width=True):
                        if st.session_state.estimator.add_feedback(actual_prob):
                            st.success("Thank you for your feedback!")
        
        elif submit:
            st.warning("Please provide at least one input field.")
    
    with tab2:
        # Model Information Tab
        st.markdown("### 🤖 Model Information")
        
        # Data statistics in cards
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
                <div class='custom-info'>
                    <h4>Training Data</h4>
                    <p>Historical Events: {}</p>
                    <p>User Feedback: {}</p>
                </div>
            """.format(
                st.session_state.estimator.model_info['historical_samples'],
                st.session_state.estimator.model_info['feedback_count']
            ), unsafe_allow_html=True)
            
        with col2:
            st.markdown("""
                <div class='custom-info'>
                    <h4>Model Status</h4>
                    <p>Version: {}</p>
                    <p>Updates: {}</p>
                </div>
            """.format(
                st.session_state.estimator.VERSION,
                st.session_state.estimator.model_info['online_updates']
            ), unsafe_allow_html=True)
        
        # Performance metrics if available
        if len(st.session_state.estimator.model_info['performance_history']['mae']) > 0:
            st.markdown("### 📈 Performance History")
            metrics_df = pd.DataFrame({
                'MAE': st.session_state.estimator.model_info['performance_history']['mae'],
                'RMSE': st.session_state.estimator.model_info['performance_history']['rmse']
            })
            st.line_chart(metrics_df)
            
            # Latest metrics in cards
            latest_mae = metrics_df['MAE'].iloc[-1]
            latest_rmse = metrics_df['RMSE'].iloc[-1]
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Latest MAE", f"{latest_mae:.4f}")
            with col2:
                st.metric("Latest RMSE", f"{latest_rmse:.4f}")

if __name__ == "__main__":
    main()
