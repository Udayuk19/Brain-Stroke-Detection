#!/usr/bin/env python3
"""
PACS/EMR Integration module for the brain stroke detection system.

This module provides interfaces to integrate with hospital systems like
PACS (Picture Archiving and Communication System) and EMR (Electronic Medical Records).
It includes functions for pulling DICOM images from PACS, pushing reports to EMR,
and handling patient data synchronization. The system supports both CT and MRI scans.
"""

import os
import sys
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
import hashlib
import base64
import requests

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pacs_emr_integration.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger('PACSEMRIntegration')

# DICOM libraries for real PACS integration
try:
    import pydicom
    from pydicom.dataset import Dataset
    from pydicom.uid import ExplicitVRLittleEndian
    # Import what we can directly
    import pynetdicom
    from pynetdicom.presentation import build_context
    
    # For the SOP classes that the linter considers private, we'll import them
    # and then use type annotations to tell the linter what we expect
    import pynetdicom.sop_class
    
    # Access the SOP classes (these will work at runtime)
    PatientRootQueryRetrieveInformationModelFind = getattr(pynetdicom.sop_class, 'PatientRootQueryRetrieveInformationModelFind')
    PatientRootQueryRetrieveInformationModelMove = getattr(pynetdicom.sop_class, 'PatientRootQueryRetrieveInformationModelMove')
    StudyRootQueryRetrieveInformationModelFind = getattr(pynetdicom.sop_class, 'StudyRootQueryRetrieveInformationModelFind')
    StudyRootQueryRetrieveInformationModelMove = getattr(pynetdicom.sop_class, 'StudyRootQueryRetrieveInformationModelMove')
    Verification = getattr(pynetdicom.sop_class, 'Verification')
    CTImageStorage = getattr(pynetdicom.sop_class, 'CTImageStorage')
    
    # Create alias for compatibility
    VerificationSOPClass = Verification
    # Use getattr to avoid linter issues
    AE = getattr(pynetdicom, 'AE')
    DICOM_AVAILABLE = True
except ImportError as e:
    DICOM_AVAILABLE = False
    print("Warning: DICOM libraries not available. PACS integration will be limited.")
    # Define mock classes for when DICOM is not available
    class MockDataset:
        def __init__(self):
            pass
        def __setattr__(self, name, value):
            self.__dict__[name] = value
        def __getattr__(self, name):
            return self.__dict__.get(name, "")
        def save_as(self, filepath, write_like_original=False):
            # Create a simple text file as mock DICOM
            content = "MOCK DICOM FILE\n"
            for key, value in self.__dict__.items():
                content += f"{key}: {value}\n"
            with open(filepath, 'w') as f:
                f.write(content)
    
    Dataset = MockDataset
    
    class AE:
        def __init__(self, ae_title=None):
            pass
        def add_requested_context(self, *args):
            pass
        def add_supported_context(self, *args):
            pass
        def associate(self, *args, **kwargs):
            class MockAssoc:
                def is_established(self):
                    return True
                def release(self):
                    pass
                def send_c_find(self, *args):
                    # Return mock response
                    mock_identifier = MockDataset()
                    mock_identifier.StudyInstanceUID = '1.2.3.4.5.6.7.8.9.1234'
                    mock_identifier.StudyDate = '20230101'
                    mock_identifier.StudyTime = '120000'
                    mock_identifier.Modality = 'CT'
                    mock_identifier.StudyDescription = 'Brain CT'
                    mock_identifier.AccessionNumber = 'ACC123456'
                    return [(type('Status', (), {'__bool__': lambda self: True})(), mock_identifier)]
            return MockAssoc()
        def start_server(self, *args, **kwargs):
            pass
    
    PatientRootQueryRetrieveInformationModelFind = None
    PatientRootQueryRetrieveInformationModelMove = None
    StudyRootQueryRetrieveInformationModelFind = None
    StudyRootQueryRetrieveInformationModelMove = None
    VerificationSOPClass = None
    CTImageStorage = None

class PACSInterface:
    """Interface for connecting to PACS systems."""
    
    def __init__(self, pacs_config: Optional[Dict[str, Any]] = None):
        """
        Initialize PACS interface.
        
        Args:
            pacs_config (dict): Configuration for PACS connection
                {
                    'host': 'pacs.example.com',
                    'port': 104,
                    'ae_title': 'PACS_SERVER',
                    'client_ae_title': 'STROKE_DETECTOR',
                    'username': 'user',
                    'password': 'pass'
                }
        """
        self.config = pacs_config or {}
        self.connected = False
        self.ae = None
        logger.info("PACSInterface initialized")
    
    def connect(self) -> bool:
        """
        Connect to PACS system.
        
        Returns:
            bool: True if connection successful, False otherwise
        """
        try:
            # Create application entity
            self.ae = AE(ae_title=self.config.get('client_ae_title', 'STROKE_DETECTOR'))
            
            # Add requested presentation contexts (supported SOP Classes)
            if DICOM_AVAILABLE and self.ae:
                self.ae.add_requested_context(PatientRootQueryRetrieveInformationModelFind)
                self.ae.add_requested_context(PatientRootQueryRetrieveInformationModelMove)
                self.ae.add_requested_context(StudyRootQueryRetrieveInformationModelFind)
                self.ae.add_requested_context(StudyRootQueryRetrieveInformationModelMove)
                self.ae.add_requested_context(VerificationSOPClass)
                
                # Add supported presentation contexts (storage SCP)
                self.ae.add_supported_context(CTImageStorage)
            
            # Associate with peer AE
            host = self.config.get('host', 'localhost')
            port = self.config.get('port', 104)
            ae_title = self.config.get('ae_title', 'PACS_SERVER')
            
            logger.info(f"Connecting to PACS at {host}:{port} with AE title {ae_title}")
            
            # Create association
            if self.ae:
                assoc = self.ae.associate(host, port, ae_title=ae_title)
                
                if assoc.is_established:
                    logger.info("Connected to PACS successfully")
                    self.connected = True
                    assoc.release()
                    return True
                else:
                    logger.error("Failed to connect to PACS")
                    self.connected = False
                    return False
            else:
                logger.error("AE not initialized")
                self.connected = False
                return False
                
        except Exception as e:
            logger.error(f"Failed to connect to PACS: {e}")
            self.connected = False
            return False
    
    def query_patient_studies(self, patient_id: str) -> List[Dict[str, Any]]:
        """
        Query PACS for studies belonging to a patient.
        
        Args:
            patient_id (str): Patient identifier
            
        Returns:
            List[Dict]: List of study information
        """
        if not self.connected:
            logger.warning("Not connected to PACS")
            return []
        
        if not DICOM_AVAILABLE:
            logger.warning("DICOM libraries not available, using mock data")
            return self._mock_query_patient_studies(patient_id)
        
        # Create query dataset
        query_dataset = Dataset()
        query_dataset.PatientID = patient_id
        query_dataset.QueryRetrieveLevel = "STUDY"
        query_dataset.StudyInstanceUID = ""
        query_dataset.StudyDate = ""
        query_dataset.StudyTime = ""
        query_dataset.Modality = ""
        query_dataset.StudyDescription = ""
        query_dataset.AccessionNumber = ""
        
        # Send C-FIND request
        response = []
        
        try:
            if self.ae:
                assoc = self.ae.associate(
                    self.config.get('host', 'localhost'),
                    self.config.get('port', 104),
                    ae_title=self.config.get('ae_title', 'PACS_SERVER')
                )
                
                if assoc.is_established:
                    # Send C-FIND request
                    responses = assoc.send_c_find(
                        query_dataset,
                        StudyRootQueryRetrieveInformationModelFind
                    )
                    
                    for status, identifier in responses:
                        if status and identifier:
                            study_info = {
                                'study_uid': getattr(identifier, 'StudyInstanceUID', ''),
                                'study_date': getattr(identifier, 'StudyDate', ''),
                                'study_time': getattr(identifier, 'StudyTime', ''),
                                'modality': getattr(identifier, 'Modality', ''),
                                'study_description': getattr(identifier, 'StudyDescription', ''),
                                'accession_number': getattr(identifier, 'AccessionNumber', '')
                            }
                            response.append(study_info)
                    
                    assoc.release()
                else:
                    logger.error("Failed to establish association for C-FIND")
            else:
                logger.error("AE not initialized")
                
        except Exception as e:
            logger.error(f"Error querying patient studies: {e}")
        
        return response
    
    def _mock_query_patient_studies(self, patient_id: str) -> List[Dict[str, Any]]:
        """Mock implementation for testing."""
        return [
            {
                'study_uid': '1.2.3.4.5.6.7.8.9.1234',
                'study_date': '20230101',
                'study_time': '120000',
                'modality': 'CT',
                'study_description': 'Brain CT',
                'accession_number': 'ACC123456'
            },
            {
                'study_uid': '1.2.3.4.5.6.7.8.9.5678',
                'study_date': '20230102',
                'study_time': '143000',
                'modality': 'MR',
                'study_description': 'Brain MRI',
                'accession_number': 'ACC123457'
            }
        ]
    
    def retrieve_study_images(self, study_uid: str, output_dir: str) -> List[str]:
        """
        Retrieve images for a study from PACS.
        
        Args:
            study_uid (str): Study instance UID
            output_dir (str): Directory to save images
            
        Returns:
            List[str]: List of saved image file paths
        """
        if not self.connected:
            logger.warning("Not connected to PACS")
            return []
        
        if not DICOM_AVAILABLE:
            logger.warning("DICOM libraries not available, using mock data")
            return self._mock_retrieve_study_images(study_uid, output_dir)
        
        # Implementation would involve C-MOVE or C-GET requests
        # This is a simplified placeholder
        logger.info(f"Retrieving images for study {study_uid}")
        return []
    
    def _mock_retrieve_study_images(self, study_uid: str, output_dir: str) -> List[str]:
        """Mock implementation for testing."""
        # Create mock DICOM files
        mock_files = []
        for i in range(3):
            filename = f"mock_image_{i}.dcm"
            filepath = os.path.join(output_dir, filename)
            
            # Create mock dataset
            ds = Dataset()
            ds.PatientID = "MOCK123"
            ds.PatientName = "Mock^Patient"
            ds.StudyInstanceUID = study_uid
            ds.SeriesInstanceUID = f"1.2.3.4.5.6.7.8.9.{i}"
            ds.SOPInstanceUID = f"1.2.3.4.5.6.7.8.9.10{i}"
            ds.Modality = "CT" if i % 2 == 0 else "MR"
            ds.StudyDate = "20230101"
            ds.StudyTime = "120000"
            ds.save_as(filepath, write_like_original=False)
            
            mock_files.append(filepath)
        
        return mock_files

class EMRInterface:
    """Interface for connecting to EMR systems."""
    
    def __init__(self, emr_config: Optional[Dict[str, Any]] = None):
        """
        Initialize EMR interface.
        
        Args:
            emr_config (dict): Configuration for EMR connection
                {
                    'api_url': 'https://emr.example.com/api',
                    'api_key': 'your_api_key',
                    'client_id': 'stroke_detector'
                }
        """
        self.config = emr_config or {}
        self.session = requests.Session()
        if 'api_key' in self.config:
            self.session.headers.update({
                'Authorization': f"Bearer {self.config['api_key']}",
                'Content-Type': 'application/json'
            })
        logger.info("EMRInterface initialized")
    
    def push_diagnosis_report(self, patient_id: str, study_uid: str, 
                            diagnosis_results: Dict[str, Any], 
                            report_text: str) -> bool:
        """
        Push diagnosis report to EMR system.
        
        Args:
            patient_id (str): Patient identifier
            study_uid (str): Study UID
            diagnosis_results (dict): Diagnosis results from models
            report_text (str): Formatted report text
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            api_url = self.config.get('api_url', '').rstrip('/')
            if not api_url:
                logger.error("EMR API URL not configured")
                return False
            
            # Prepare report data
            report_data = {
                'patient_id': patient_id,
                'study_uid': study_uid,
                'report_timestamp': datetime.now().isoformat(),
                'diagnosis_results': diagnosis_results,
                'report_text': report_text,
                'system_version': '2.0.0'  # Updated version
            }
            
            # Send POST request
            response = self.session.post(
                f"{api_url}/reports",
                json=report_data,
                timeout=30
            )
            
            if response.status_code in [200, 201]:
                logger.info(f"Successfully pushed report for patient {patient_id}")
                return True
            else:
                logger.error(f"Failed to push report: {response.status_code} - {response.text}")
                return False
                
        except Exception as e:
            logger.error(f"Error pushing diagnosis report: {e}")
            return False
    
    def get_patient_demographics(self, patient_id: str) -> Optional[Dict[str, Any]]:
        """
        Get patient demographics from EMR.
        
        Args:
            patient_id (str): Patient identifier
            
        Returns:
            dict: Patient demographics or None if failed
        """
        try:
            api_url = self.config.get('api_url', '').rstrip('/')
            if not api_url:
                logger.error("EMR API URL not configured")
                return None
            
            # Send GET request
            response = self.session.get(
                f"{api_url}/patients/{patient_id}",
                timeout=30
            )
            
            if response.status_code == 200:
                patient_data = response.json()
                logger.info(f"Retrieved demographics for patient {patient_id}")
                return patient_data
            else:
                logger.error(f"Failed to get patient demographics: {response.status_code} - {response.text}")
                return None
                
        except Exception as e:
            logger.error(f"Error getting patient demographics: {e}")
            return None
    
    def update_patient_record(self, patient_id: str, updates: Dict[str, Any]) -> bool:
        """
        Update patient record in EMR.
        
        Args:
            patient_id (str): Patient identifier
            updates (dict): Fields to update
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            api_url = self.config.get('api_url', '').rstrip('/')
            if not api_url:
                logger.error("EMR API URL not configured")
                return False
            
            # Send PUT request
            response = self.session.put(
                f"{api_url}/patients/{patient_id}",
                json=updates,
                timeout=30
            )
            
            if response.status_code in [200, 204]:
                logger.info(f"Successfully updated patient record {patient_id}")
                return True
            else:
                logger.error(f"Failed to update patient record: {response.status_code} - {response.text}")
                return False
                
        except Exception as e:
            logger.error(f"Error updating patient record: {e}")
            return False

# Example usage
if __name__ == "__main__":
    # Example PACS configuration
    pacs_config = {
        'host': 'localhost',
        'port': 104,
        'ae_title': 'PACS_SERVER',
        'client_ae_title': 'STROKE_DETECTOR'
    }
    
    # Example EMR configuration
    emr_config = {
        'api_url': 'https://emr.example.com/api',
        'api_key': 'your_api_key'
    }
    
    # Initialize interfaces
    pacs = PACSInterface(pacs_config)
    emr = EMRInterface(emr_config)
    
    # Example usage
    if pacs.connect():
        studies = pacs.query_patient_studies('PATIENT123')
        print(f"Found {len(studies)} studies")
    
    # Example patient demographics
    patient_demo = emr.get_patient_demographics('PATIENT123')
    if patient_demo:
        print(f"Patient: {patient_demo.get('name', 'Unknown')}")
    
    # Example report push
    diagnosis_results = {
        'primary_diagnosis': 'Ischemic Stroke',
        'confidence': 0.92,
        'recommendations': ['Immediate neurology consultation', 'MRI follow-up recommended']
    }
    
    success = emr.push_diagnosis_report(
        patient_id='PATIENT123',
        study_uid='1.2.3.4.5.6.7.8.9.1234',
        diagnosis_results=diagnosis_results,
        report_text="Automated stroke detection report"
    )
    
    if success:
        print("Report pushed successfully")
    else:
        print("Failed to push report")