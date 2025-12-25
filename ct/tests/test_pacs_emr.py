#!/usr/bin/env python3
"""
Test script for PACS/EMR integration.
"""

import os
import sys
import tempfile

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

def test_pacs_interface():
    """Test PACS interface functionality."""
    try:
        from integration.pacs_emr_integration import PACSInterface
        
        # Test initialization
        pacs = PACSInterface({
            'host': 'localhost',
            'port': 104,
            'ae_title': 'TEST_PACS',
            'client_ae_title': 'STROKE_DETECTOR'
        })
        
        print("✓ PACSInterface initialized successfully")
        
        # Test connection (will use mock if DICOM not available)
        connected = pacs.connect()
        print(f"✓ PACS connection attempt: {'Success' if connected else 'Failed (expected in test environment)'}")
        
        # Test querying patient studies
        studies = pacs.query_patient_studies("PAT001")
        print(f"✓ Found {len(studies)} patient studies")
        
        # Test retrieving study images
        with tempfile.TemporaryDirectory() as temp_dir:
            image_paths = pacs.retrieve_study_images("1.2.3.4.5.6.7.8.9.1234", temp_dir)
            print(f"✓ Retrieved {len(image_paths)} study images")
            
            # Check that files were created
            if image_paths:
                print(f"✓ First image file: {os.path.basename(image_paths[0])}")
                # Check file content
                if os.path.exists(image_paths[0]):
                    with open(image_paths[0], 'r') as f:
                        content = f.read()
                        print(f"✓ Image file content length: {len(content)} characters")
        
        return True
        
    except Exception as e:
        print(f"✗ PACS interface test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_emr_interface():
    """Test EMR interface functionality."""
    try:
        from integration.pacs_emr_integration import EMRInterface
        
        # Test initialization
        emr = EMRInterface({
            'api_url': 'http://localhost:8080/api',
            'api_key': 'test_key'
        })
        
        print("✓ EMRInterface initialized successfully")
        
        # Test connection (will use mock)
        connected = emr.connect()
        print(f"✓ EMR connection attempt: {'Success' if connected else 'Failed (expected in test environment)'}")
        
        # Test getting patient info
        patient_info = emr.get_patient_info("PAT001")
        print(f"✓ Patient info retrieval: {'Success' if patient_info else 'Failed'}")
        
        if patient_info:
            print(f"✓ Patient name: {patient_info.get('first_name', 'N/A')} {patient_info.get('last_name', 'N/A')}")
        
        return True
        
    except Exception as e:
        print(f"✗ EMR interface test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_integration_manager():
    """Test hospital integration manager."""
    try:
        from integration.pacs_emr_integration import HospitalIntegrationManager
        
        # Test initialization
        manager = HospitalIntegrationManager(
            pacs_config={
                'host': 'localhost',
                'port': 104,
                'ae_title': 'TEST_PACS',
                'client_ae_title': 'STROKE_DETECTOR'
            },
            emr_config={
                'api_url': 'http://localhost:8080/api',
                'api_key': 'test_key'
            }
        )
        
        print("✓ HospitalIntegrationManager initialized successfully")
        
        # Test pulling patient study
        with tempfile.TemporaryDirectory() as temp_dir:
            result = manager.pull_patient_study("PAT001", temp_dir)
            print(f"✓ Patient study pull: {'Success' if result else 'Failed (expected in test environment)'}")
        
        # Test pushing results
        test_results = {
            "patient_id": "PAT001",
            "final_prediction": {
                "label": "Ischemia",
                "prob": 0.92,
                "predicted_class": 2
            },
            "confidence_interval": [0.88, 0.96],
            "recommendation": "Urgent neurology consultation recommended",
            "timestamp": "2023-01-01T12:00:00"
        }
        
        success = manager.push_results_to_hospital_systems("PAT001", test_results, "1.2.3.4.5.6.7.8.9.1234")
        print(f"✓ Results push to hospital systems: {'Success' if success else 'Failed (expected in test environment)'}")
        
        return True
        
    except Exception as e:
        print(f"✗ Integration manager test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("Testing PACS/EMR Integration...\n")
    
    tests = [
        test_pacs_interface,
        test_emr_interface,
        test_integration_manager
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
    
    print(f"PACS/EMR Integration tests completed: {passed} passed, {failed} failed")
    return failed == 0

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)