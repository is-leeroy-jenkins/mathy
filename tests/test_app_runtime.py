"""Streamlit application startup and model navigation regression coverage."""
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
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
