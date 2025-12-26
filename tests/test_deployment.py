#!/usr/bin/env python3
"""
Deployment tests for the brain stroke detection system.

This script tests the deployment components including:
- Health check endpoint
- Docker configuration
- Validation scripts
- Monitoring components
"""

import os
import sys
import subprocess
import time
import requests
import json

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

def test_health_endpoint():
    """Test the health check endpoint."""
    print("Testing health check endpoint...")
    
    try:
        # Import the Flask app
        from webapp.app import app
        
        # Create a test client
        with app.test_client() as client:
            # Test health endpoint
            response = client.get('/health')
            
            # Check response
            assert response.status_code == 200, f"Expected status 200, got {response.status_code}"
            
            # Parse JSON response
            data = json.loads(response.data)
            
            # Check required fields
            assert 'status' in data, "Missing 'status' field in health response"
            assert 'timestamp' in data, "Missing 'timestamp' field in health response"
            assert 'components' in data, "Missing 'components' field in health response"
            
            print("✓ Health endpoint test passed")
            return True
            
    except Exception as e:
        print(f"✗ Health endpoint test failed: {e}")
        return False

def test_docker_files():
    """Test that Docker files exist and are valid."""
    print("Testing Docker configuration files...")
    
    try:
        # Check Dockerfile exists
        assert os.path.exists('Dockerfile'), "Dockerfile not found"
        
        # Check docker-compose.yml exists
        assert os.path.exists('docker-compose.yml'), "docker-compose.yml not found"
        
        # Check deployment_requirements.txt exists
        assert os.path.exists('deployment_requirements.txt'), "deployment_requirements.txt not found"
        
        # Check Dockerfile content
        with open('Dockerfile', 'r') as f:
            docker_content = f.read()
            assert 'FROM python:3.9-slim' in docker_content, "Dockerfile missing base image"
            assert 'COPY . .' in docker_content, "Dockerfile missing copy command"
            assert 'CMD ["python", "src/webapp/app.py"]' in docker_content, "Dockerfile missing CMD"
        
        # Check docker-compose content
        with open('docker-compose.yml', 'r') as f:
            compose_content = f.read()
            assert 'brain-stroke-detection' in compose_content, "docker-compose missing service definition"
            assert 'ports:' in compose_content, "docker-compose missing ports"
        
        print("✓ Docker configuration test passed")
        return True
        
    except Exception as e:
        print(f"✗ Docker configuration test failed: {e}")
        return False

def test_validation_scripts():
    """Test that validation scripts exist and are importable."""
    print("Testing validation scripts...")
    
    try:
        # Check validation script exists
        validation_script = 'src/validation/validate_models.py'
        assert os.path.exists(validation_script), f"Validation script {validation_script} not found"
        
        # Try to import the validation module
        import validation.validate_models
        
        # Check that ModelValidator class exists
        from validation.validate_models import ModelValidator
        assert hasattr(ModelValidator, '__init__'), "ModelValidator missing __init__ method"
        assert hasattr(ModelValidator, 'run_full_validation'), "ModelValidator missing run_full_validation method"
        
        print("✓ Validation scripts test passed")
        return True
        
    except Exception as e:
        print(f"✗ Validation scripts test failed: {e}")
        return False

def test_monitoring_scripts():
    """Test that monitoring scripts exist and are importable."""
    print("Testing monitoring scripts...")
    
    try:
        # Check monitoring script exists
        monitoring_script = 'src/monitoring/model_monitor.py'
        assert os.path.exists(monitoring_script), f"Monitoring script {monitoring_script} not found"
        
        # Try to import the monitoring module
        import monitoring.model_monitor
        
        # Check that ModelMonitor class exists
        from monitoring.model_monitor import ModelMonitor
        assert hasattr(ModelMonitor, '__init__'), "ModelMonitor missing __init__ method"
        assert hasattr(ModelMonitor, 'log_prediction'), "ModelMonitor missing log_prediction method"
        assert hasattr(ModelMonitor, 'compute_performance_metrics'), "ModelMonitor missing compute_performance_metrics method"
        
        print("✓ Monitoring scripts test passed")
        return True
        
    except Exception as e:
        print(f"✗ Monitoring scripts test failed: {e}")
        return False

def test_integration_scripts():
    """Test that integration scripts exist and are importable."""
    print("Testing integration scripts...")
    
    try:
        # Check integration script exists
        integration_script = 'src/integration/pacs_emr_integration.py'
        assert os.path.exists(integration_script), f"Integration script {integration_script} not found"
        
        # Try to import the integration module
        import integration.pacs_emr_integration
        
        # Check that key classes exist
        from integration.pacs_emr_integration import PACSInterface, EMRInterface, HospitalIntegrationManager
        assert hasattr(PACSInterface, '__init__'), "PACSInterface missing __init__ method"
        assert hasattr(EMRInterface, '__init__'), "EMRInterface missing __init__ method"
        assert hasattr(HospitalIntegrationManager, '__init__'), "HospitalIntegrationManager missing __init__ method"
        
        print("✓ Integration scripts test passed")
        return True
        
    except Exception as e:
        print(f"✗ Integration scripts test failed: {e}")
        return False

def run_all_tests():
    """Run all deployment tests."""
    print("Running deployment tests...\n")
    
    tests = [
        test_health_endpoint,
        test_docker_files,
        test_validation_scripts,
        test_monitoring_scripts,
        test_integration_scripts
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"✗ Test {test.__name__} crashed: {e}")
            failed += 1
        print()  # Add blank line between tests
    
    print(f"Deployment tests completed: {passed} passed, {failed} failed")
    return failed == 0

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)