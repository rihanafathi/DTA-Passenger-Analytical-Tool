# 🚉 DTA Passenger Analytical Tool

A **Streamlit-based analytics dashboard** for transit data, built with clean architecture, SOLID principles, and full unit test coverage.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Tests](https://img.shields.io/badge/tests-passed-green)
![License](https://img.shields.io/badge/license-MIT-blue)

---

## 📋 Table of Contents

1. [Overview](#overview)  
2. [Features](#features)  
3. [Architecture & Design](#architecture--design)  
   - SOLID Principles  
   - Design Patterns  
4. [Installation & Usage](#installation--usage)  
5. [Project Structure](#project-structure)  
6. [Testing](#testing)  
7. [Contributing](#contributing)  
8. [License](#license)  

---

## 📌 Overview

This project processes, analyzes, and visualizes transit passenger data, focusing on:

- Identifying peak congestion  
- Detecting anomalies (service disruptions)  
- Visualizing route popularity and regional performance  

The code is structured to be easily understandable, extendable, and testable.

---

## ✨ Features

- Hourly, daily, monthly passenger flow analytics  
- Heatmaps for station-hour traffic  
- Anomaly detection for service disruptions  
- Route usage & transfer point ranking  
- Borough-level statistics & trends  

---

## 🧱 Architecture & Design

### SOLID Principles

- **Single Responsibility** – each class/module does one thing (validation, processing, rendering, filtering)  
- **Open/Closed** – easy to add new chart types or analysis modules without modifying existing code  
- **Liskov Substitution** – interchangeable renderer or analyzer classes  
- **Interface Segregation** – small, specific interfaces (e.g. filters)  
- **Dependency Inversion** – high-level modules depend on abstractions, not concrete classes  

### Design Patterns Used

- **Factory Pattern** – produce different chart types dynamically  
- **Strategy Pattern** – switch between anomaly detection strategies  
- **Observer Pattern** (or event-driven updates) – filters updating views  
- **Repository Pattern** – abstract data access from business logic  

---

## 🛠 Installation & Usage

```bash
# Clone the repo
git clone https://github.com/rihanafathi/DTA-Passenger-Analytical-Tool.git
cd DTA-Passenger-Analytical-Tool

# Install dependencies
pip install -r requirements.txt

# Run the dashboard
streamlit run dta_passenger_app.py


📂 Project Structure

dta-passenger-analytics/
│
├── dta_passenger_app.py          # Main Streamlit application
├── data_manager.py               # Handles data upload & preprocessing
├── processors/                   # Validation, transformation, anomaly detection
├── renderers/                    # Chart rendering classes (Factory pattern)
├── tests/                        # Pytest unit tests
└── requirements.txt
