"""
🎓 Automated Answer Grading System - Smart Launcher
Handles all setup and provides multiple ways to run the application
"""

import os
import sys
import subprocess
import platform

def clear_screen():
    """Clear console screen"""
    os.system('cls' if os.name == 'nt' else 'clear')

def print_header():
    """Print formatted header"""
    print("\n" + "="*80)
    print("  🎓 AUTOMATED ANSWER GRADING SYSTEM v2.0 - Launcher")
    print("="*80 + "\n")

def print_menu():
    """Display main menu"""
    print("Select how you want to run the application:\n")
    print("  1️⃣  Run Web Interface (Streamlit) - Recommended")
    print("       → Modern, interactive, cross-platform web UI")
    print("       → Best for: Chrome, Firefox, Edge browsers")
    print()
    print("  2️⃣  Run Desktop Application (Tkinter)")
    print("       → Lightweight, traditional desktop interface")
    print("       → Best for: Windows, lightweight systems")
    print()
    print("  3️⃣  Run System Diagnostics")
    print("       → Verify all components and dependencies")
    print("       → Best for: Troubleshooting and setup")
    print()
    print("  4️⃣  Install Dependencies")
    print("       → Install all required Python packages")
    print("       → Best for: First-time setup")
    print()
    print("  0️⃣  Exit")
    print()

def check_dependencies():
    """Check if required packages are installed"""
    required = ['tensorflow', 'easyocr', 'pandas', 'streamlit']
    missing = []
    
    for package in required:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    return missing

def install_dependencies():
    """Install required dependencies"""
    print("\n📦 Installing dependencies...")
    print("This may take 5-10 minutes depending on your internet speed.\n")
    
    requirements_file = os.path.join(os.path.dirname(__file__), 'requirements.txt')
    
    if os.path.exists(requirements_file):
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--upgrade', 'pip'])
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', requirements_file])
            print("\n✅ Dependencies installed successfully!")
            return True
        except subprocess.CalledProcessError as e:
            print(f"\n❌ Error installing dependencies: {e}")
            return False
    else:
        print(f"\n❌ requirements.txt not found!")
        return False

def run_streamlit():
    """Launch Streamlit web interface"""
    print("\n🌐 Starting Web Interface (Streamlit)...\n")
    try:
        streamlit_file = os.path.join(os.path.dirname(__file__), 'ui', 'streamlit_app.py')
        if os.path.exists(streamlit_file):
            subprocess.call([sys.executable, '-m', 'streamlit', 'run', streamlit_file])
        else:
            print("❌ streamlit_app.py not found!")
    except KeyboardInterrupt:
        print("\n\n👋 Streamlit app closed.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\n💡 Make sure Streamlit is installed: pip install streamlit")

def run_desktop():
    """Launch Tkinter desktop application"""
    print("\n🖥️  Starting Desktop Application (Tkinter)...\n")
    try:
        main_file = os.path.join(os.path.dirname(__file__), 'main.py')
        if os.path.exists(main_file):
            subprocess.call([sys.executable, main_file])
        else:
            print("❌ main.py not found!")
    except KeyboardInterrupt:
        print("\n\n👋 Desktop app closed.")
    except Exception as e:
        print(f"\n❌ Error: {e}")

def run_diagnostics():
    """Run diagnostic tests"""
    print("\n🔍 Running System Diagnostics...\n")
    try:
        diagnostics_file = os.path.join(os.path.dirname(__file__), 'diagnostics.py')
        if os.path.exists(diagnostics_file):
            subprocess.call([sys.executable, diagnostics_file])
        else:
            print("❌ diagnostics.py not found!")
    except Exception as e:
        print(f"\n❌ Error: {e}")

def main():
    """Main launcher logic"""
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    while True:
        clear_screen()
        print_header()
        
        # Check for missing dependencies
        missing = check_dependencies()
        if missing:
            print(f"⚠️  Missing packages: {', '.join(missing)}")
            print("   Run option 4 to install them.\n")
        
        print_menu()
        choice = input("Enter your choice (0-4): ").strip()
        
        if choice == '1':
            missing = check_dependencies()
            if missing:
                print(f"\n❌ Missing required packages: {', '.join(missing)}")
                print("   Please install dependencies first (Option 4)")
                input("\nPress Enter to continue...")
            else:
                run_streamlit()
        
        elif choice == '2':
            missing = check_dependencies()
            if missing:
                print(f"\n❌ Missing required packages: {', '.join(missing)}")
                print("   Please install dependencies first (Option 4)")
                input("\nPress Enter to continue...")
            else:
                run_desktop()
        
        elif choice == '3':
            run_diagnostics()
            input("\nPress Enter to continue...")
        
        elif choice == '4':
            if install_dependencies():
                input("\n✅ Installation complete! Press Enter to return to menu...")
            else:
                input("\n❌ Installation failed. Press Enter to return to menu...")
        
        elif choice == '0':
            print("\n👋 Thank you for using Automated Answer Grading System!")
            print("   Happy grading! 🎓\n")
            sys.exit(0)
        
        else:
            print("\n❌ Invalid choice. Please try again.")
            input("Press Enter to continue...")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Application terminated by user.")
        sys.exit(0)
