"""Streamlit application startup and model navigation regression coverage."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest


class ApplicationRuntime( unittest.TestCase ):
	"""Exercise the standard Streamlit application."""

	def test_startup_and_model_navigation( self ) -> None:
		"""Verify startup and supervised model modes render without uncaught exceptions."""
		path = Path( __file__ ).resolve( ).parents[ 1 ] / 'app.py'
		app = AppTest.from_file( str( path ), default_timeout=90 ).run( )
		self.assertFalse( app.exception, str( app.exception ) )
		for mode in [ 'Classification Models', 'Regression Models' ]:
			app.radio( key='ml_mode_radio' ).set_value( mode ).run( )
			self.assertFalse( app.exception, str( app.exception ) )

	def test_prepared_data_handoff( self ) -> None:
		"""Verify preprocessing and navigation preserve model inputs across reruns.

		Purpose:
		    Exercises the standalone mode for classification, regression, and clustering
		    with a deterministic dataset and verifies the prepared frame reaches the model.
		"""
		path = Path( __file__ ).resolve( ).parents[ 1 ] / 'app.py'
		rows = range( 40 )
		df_source = pd.DataFrame( { 'Measurement': [ i * 1.5 for i in rows ],
			'Signal': [ (i % 7) * 0.5 for i in rows ],
			'Outcome': [ i * 2.0 + i % 3 for i in rows ],
			'Class': [ 'A' if i < 20 else 'B' for i in rows ] } )
		for destination, prefix, target in (
			('Classification Models', 'classification', 'Class'),
			('Regression Models', 'regression', 'Outcome'),
			('Clustering Models', 'cluster', None),
		):
			with self.subTest( destination=destination ), patch( 'pandas.read_excel',
					return_value=df_source ):
				app = AppTest.from_file( str( path ), default_timeout=90 ).run( )
				app.radio( key='ml_mode_radio' ).set_value( 'Feature Engineering' ).run( )
				app.selectbox( key='feature_engineering_destination' ).set_value( destination ).run( )
				if target is not None:
					app.multiselect( key=f'{prefix}_features' ).set_value(
						[ 'Measurement', 'Signal' ] ).run( )
					app.selectbox( key=f'{prefix}_target' ).set_value( target ).run( )
				else:
					next( widget for widget in app.multiselect if widget.label == 'Select Features'
						).set_value( [ 'Measurement', 'Signal' ] ).run( )

				app.button( key=f'{prefix}_create_dataset' ).click( ).run( )
				self.assertFalse( app.exception, str( app.exception ) )

				scaler = 'minmax' if prefix == 'cluster' else 'standard'
				app.multiselect( key=f'{prefix}_{scaler}_scaler_cols' ).set_value(
					[ 'Measurement' ] ).run( )
				app.button( key=f'{prefix}_{scaler}_scaler_apply' ).click( ).run( )
				self.assertFalse( app.exception, str( app.exception ) )
				df_prepared = app.session_state[ 'df_processed' ].copy( )
				self.assertFalse( df_prepared[ 'Measurement' ].equals( df_source[ 'Measurement' ] ) )

				next( button for button in app.button if
					button.label == f'Use Prepared Data in {destination}' ).click( ).run( )
				self.assertFalse( app.exception, str( app.exception ) )
				self.assertEqual( app.session_state[ 'active_mode' ], destination )
				self.assertNotIn( f'{prefix}_{scaler}_scaler_apply',
					[ button.key for button in app.button ] )
				app.run( )
				self.assertFalse( app.exception, str( app.exception ) )
				pd.testing.assert_frame_equal( app.session_state[ 'df_processed' ], df_prepared )

	def test_model_time_preprocessing( self ) -> None:
		"""Verify fitted preprocessing uses the correct sample partition for each mode."""
		path = Path( __file__ ).resolve( ).parents[ 1 ] / 'app.py'
		rows = np.arange( 40 )
		df_source = pd.DataFrame( { 'Measurement': rows * 1.5,
			'Signal': (rows % 7) * 0.5, 'Outcome': rows * 2.0 + rows % 3,
			'Class': np.where( rows < 20, 'A', 'B' ),
			'Category': np.where( rows % 2, 'urban', 'rural' ) } )
		_, held_out = train_test_split( rows, test_size=0.2, random_state=42 )
		df_source.loc[ held_out, 'Measurement' ] += 1000
		df_source.loc[ held_out, 'Category' ] = 'unseen'
		for destination, prefix, target, run_key in (
			('Classification Models', 'classification', 'Class', 'classification_logistic_train'),
			('Regression Models', 'regression', 'Outcome', 'regression_ols_train'),
			('Clustering Models', 'cluster', None, 'cluster_kmeans_run'),
		):
			with self.subTest( destination=destination ), patch( 'pandas.read_excel',
					return_value=df_source ):
				app = AppTest.from_file( str( path ), default_timeout=90 ).run( )
				app.radio( key='ml_mode_radio' ).set_value( 'Feature Engineering' ).run( )
				app.selectbox( key='feature_engineering_destination' ).set_value( destination ).run( )
				features = next( widget for widget in app.multiselect if widget.label == 'Select Features' )
				selected = [ 'Measurement', 'Signal' ]
				if prefix == 'regression':
					selected.append( 'Category' )
				features.set_value( selected ).run( )
				if target is not None:
					app.selectbox( key=f'{prefix}_target' ).set_value( target ).run( )

				app.button( key=f'{prefix}_create_dataset' ).click( ).run( )
				key = f'preprocessing_{destination}'
				app.selectbox( key=f'{key}_method' ).set_value( 'Standard Scaler' ).run( )
				if prefix == 'regression':
					app.multiselect( key=f'{key}_columns' ).set_value(
						[ 'Measurement', 'Signal' ] ).run( )
				app.button( key=f'{key}_add' ).click( ).run( )
				if prefix == 'regression':
					app.selectbox( key=f'{key}_method' ).set_value( 'One-Hot Encoder' ).run( )
					app.multiselect( key=f'{key}_columns' ).set_value( [ 'Category' ] ).run( )
					app.button( key=f'{key}_add' ).click( ).run( )

				use_settings = app.button( key=f'{key}_use' )
				self.assertFalse( use_settings.disabled )
				use_settings.click( ).run( )
				self.assertFalse( app.exception, str( app.exception ) )
				self.assertEqual( app.session_state[ 'active_mode' ], destination )
				self.assertIn( run_key, [ button.key for button in app.button ],
					str( [ warning.value for warning in app.warning ] ) )
				app.button( key=run_key ).click( ).run( )
				self.assertFalse( app.exception, str( app.exception ) )
				self.assertFalse( app.error, str( app.error ) )
				if target is None:
					df_input = app.session_state[ 'X_data' ]
					np.testing.assert_allclose( df_input.mean( ), 0, atol=1e-9 )
					self.assertEqual( len( app.session_state[ 'df_cluster_kmeans_results' ] ), len( rows ) )
				else:
					X_train = app.session_state[ 'X_train' ]
					X_test = app.session_state[ 'X_test' ]
					self.assertEqual( X_train.shape[ 1 ], X_test.shape[ 1 ] )
					np.testing.assert_allclose( X_train[ :, :2 ].mean( axis=0 ), 0, atol=1e-9 )
					if prefix == 'regression':
						self.assertEqual( X_train.shape[ 1 ], 4 )
						np.testing.assert_array_equal( X_test[ :, 2: ], 0 )
					self.assertGreater( X_test[ :, 0 ].mean( ), 10 )
