"""Streamlit application startup and model navigation regression coverage."""
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from sklearn.datasets import make_s_curve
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

	def test_classification_nonlinear_embeddings( self ) -> None:
		"""Verify embedding controls update and reset classification inputs."""
		self.check_nonlinear_embeddings( 'Classification Models', 'classification', 'Species' )

	def test_classification_feature_engineering_charts( self ) -> None:
		"""Verify the engineered editor, charts, and working dataset transitions."""
		path = Path( __file__ ).resolve( ).parents[ 1 ] / 'app.py'
		X, _ = make_s_curve( 40, random_state=42 )
		df_source = pd.DataFrame( X, columns=[ 'Length', 'Width', 'Depth' ] )
		df_source[ 'Description' ] = [ 'red apple', 'green pear' ] * 20
		df_source[ 'Species' ] = [ 'A', 'B' ] * 20
		with patch( 'pandas.read_excel', return_value=df_source ):
			app = AppTest.from_file( str( path ), default_timeout=90 ).run( )
			app.radio( key='ml_mode_radio' ).set_value( 'Classification Models' ).run( )
			next( control for control in app.multiselect if control.label == 'Select Features' ).set_value(
				[ 'Length', 'Width', 'Depth', 'Description' ] ).run( )
			app.selectbox( key='classification_target' ).set_value( 'Species' )
			app.button( key='classification_create_dataset' ).click( ).run( )
			self.assertNotIn( '##### Processed Data', [ item.value for item in app.markdown ] )
			for method, columns, title in (
					('count_vectorizer', [ 'Description' ], 'Count Vectorizer'),
					('variance_threshold', [ 'Length', 'Width' ], 'Variance Threshold'),
					('pca', [ 'Length', 'Width' ], 'PCA') ):
				app.multiselect( key=f'classification_{method}_cols' ).set_value( columns )
				if method == 'pca':
					app.number_input( key='classification_pca_components' ).set_value( 1 )
				app.button( key=f'classification_{method}_apply' ).click( ).run( )
				self.assertFalse( app.exception, str( app.exception ) )
				self.assertNotIn( '##### Processed Data', [ item.value for item in app.markdown ] )
				self.assertEqual( len( app.get( 'plotly_chart' ) ), 2 )
				nodes = list( app.main )
				editor_position, editor = next( (index, node) for index, node in enumerate( nodes )
					if node.type == 'dataframe' and node.proto.id.endswith(
						'-classification_feature_engineered_data' ) )
				self.assertGreater( editor_position, next( index for index, node in enumerate( nodes )
					if node.type == 'button' and node.key == 'classification_tsne_reset' ) )
				self.assertIn( '##### Feature-Engineered Data', [ item.value for item in app.markdown ] )
				self.assertLess( editor_position,
					next( index for index, node in enumerate( nodes ) if node.type == 'plotly_chart' ) )
				pd.testing.assert_frame_equal( editor.value, app.session_state[ 'df_processed' ] )
				charts = app.session_state[ 'classification_feature_charts' ]
				self.assertTrue( all( heading.startswith( title ) for _, heading in charts ) )
			self.assertEqual( charts[ 0 ][ 0 ].data[ 0 ].type, 'histogram' )
			self.assertEqual( { trace.name for trace in charts[ 0 ][ 0 ].data }, { 'A', 'B' } )

			app.multiselect( key='classification_isomap_cols' ).set_value( [ 'Depth' ] )
			app.number_input( key='classification_isomap_neighbors' ).set_value( len( df_source ) )
			app.button( key='classification_isomap_apply' ).click( ).run( )
			self.assertTrue( app.error )
			self.assertEqual( len( app.get( 'plotly_chart' ) ), 2 )
			self.assertEqual( app.session_state[ 'classification_feature_charts' ][ 0 ][ 1 ],
				charts[ 0 ][ 1 ] )

			app.multiselect( key='classification_standard_scaler_cols' ).set_value( [ 'Depth' ] )
			app.button( key='classification_standard_scaler_apply' ).click( ).run( )
			self.assertFalse( app.exception, str( app.exception ) )
			self.assertFalse( app.get( 'plotly_chart' ) )
			processed_editor = next( editor for editor in app.dataframe
				if editor.proto.id.endswith( '-classification_processed_data' ) )
			df_processed_preview = processed_editor.value
			self.assertIn( 'Description', df_processed_preview )
			self.assertFalse( df_processed_preview[ 'Depth' ].equals(
				app.session_state[ 'df_working' ][ 'Depth' ] ) )
			app.multiselect( key='classification_pca_cols' ).set_value( [ 'Depth' ] )
			app.number_input( key='classification_pca_components' ).set_value( 1 )
			app.button( key='classification_pca_apply' ).click( ).run( )
			self.assertEqual( len( app.get( 'plotly_chart' ) ), 2 )
			processed_editor = next( editor for editor in app.dataframe
				if editor.proto.id.endswith( '-classification_processed_data' ) )
			pd.testing.assert_frame_equal( processed_editor.value, df_processed_preview )
			self.assertNotEqual( list( df_processed_preview.columns ),
				list( app.session_state[ 'df_processed' ].columns ) )
			app.button( key='classification_create_dataset' ).click( ).run( )
			self.assertFalse( app.get( 'plotly_chart' ) )
			self.assertNotIn( '##### Processed Data', [ item.value for item in app.markdown ] )
			self.assertTrue( app.session_state[ 'df_processed' ].empty )
			self.assertFalse( any( editor.proto.id.endswith( '-classification_feature_engineered_data' )
				for editor in app.dataframe ) )
			self.assertEqual( app.session_state[ 'active_features' ],
				[ 'Length', 'Width', 'Depth', 'Description' ] )

			app.multiselect( key='classification_pca_cols' ).set_value( [ 'Length', 'Width', 'Depth' ] )
			app.number_input( key='classification_pca_components' ).set_value( 1 )
			app.button( key='classification_pca_apply' ).click( ).run( )
			self.assertEqual( app.session_state[ 'active_features' ], [ 'pca_1', 'Description' ] )
			app.button( key='classification_pca_reset' ).click( ).run( )
			self.assertFalse( app.exception, str( app.exception ) )
			self.assertFalse( app.get( 'plotly_chart' ) )
			self.assertEqual( app.session_state[ 'active_features' ],
				[ 'Length', 'Width', 'Depth', 'Description' ] )
			self.assertEqual( app.session_state[ 'active_targets' ], [ 'Species' ] )
			pd.testing.assert_frame_equal( app.session_state[ 'df_features' ],
				app.session_state[ 'df_working' ][ app.session_state[ 'active_features' ] ] )

			columns = [ 'Length', 'Width' ]
			threshold = float( df_source[ columns ].var( ddof=0 ).mean( ) )
			app.multiselect( key='classification_variance_threshold_cols' ).set_value( columns )
			app.number_input( key='classification_variance_threshold_value' ).set_value( threshold )
			app.button( key='classification_variance_threshold_apply' ).click( ).run( )
			self.assertFalse( app.exception, str( app.exception ) )
			selection, _ = app.session_state[ 'classification_feature_charts' ][ 1 ]
			self.assertEqual( [ trace.name for trace in selection.data ], [ 'Retained', 'Removed' ] )
			self.assertNotEqual( selection.data[ 0 ].marker.pattern.shape, selection.data[ 1 ].marker.pattern.shape )

	def test_regression_nonlinear_embeddings( self ) -> None:
		"""Verify embedding controls update and reset regression inputs."""
		self.check_nonlinear_embeddings( 'Regression Models', 'regression', 'Outcome' )

	def test_clustering_nonlinear_embeddings( self ) -> None:
		"""Verify embedding controls update and reset clustering inputs."""
		self.check_nonlinear_embeddings( 'Clustering Models', 'cluster', 'Outcome' )

	def check_nonlinear_embeddings( self, mode: str, prefix: str, target: str ) -> None:
		"""Exercise every embedding with a preserved target and an unselected predictor.

		Args:
		    mode (str): Model mode to open.
		    prefix (str): Widget namespace for the model.
		    target (str): Target column to preserve.
		"""
		path = Path( __file__ ).resolve( ).parents[ 1 ] / 'app.py'
		X, distance = make_s_curve( 60, noise=0.01, random_state=42 )
		embedded_columns = [ 'Length', 'Width', 'Depth' ]
		df_source = pd.DataFrame( X, columns=embedded_columns )
		df_source[ 'Unselected' ] = distance ** 2
		df_source[ 'Outcome' ] = distance
		df_source[ 'Species' ] = [ 'A', 'B' ] * len( X[ ::2 ] )
		features = embedded_columns + [ 'Unselected' ]
		with patch( 'pandas.read_excel', return_value=df_source ):
			app = AppTest.from_file( str( path ), default_timeout=90 ).run( )
			app.radio( key='ml_mode_radio' ).set_value( mode ).run( )
			next( control for control in app.multiselect if
				control.label == 'Select Features' ).set_value( features ).run( )
			if prefix == 'cluster':
				next( control for control in app.multiselect if
					control.label == 'Select Targets' ).set_value( [ target ] )
			else:
				app.selectbox( key=f'{prefix}_target' ).set_value( target )

			app.button( key=f'{prefix}_create_dataset' ).click( ).run( )
			self.assertFalse( app.exception, str( app.exception ) )
			processing_sections = [ '##### Data Preprocessing', '##### Processed Data',
				'##### Feature Engineering & Selection' ]
			expected_sections = [ '##### Data Preprocessing', '##### Feature Engineering & Selection' ]
			self.assertEqual( [ item.value for item in app.markdown if item.value in
				processing_sections ], expected_sections )
			self.assertTrue( app.session_state[ 'df_processed' ].empty )
			labels = [ block.label for block in [ *app.expander, *app.get( 'status' ) ] ]
			for label in (
					'Non-Linear Embedding', 'Locally Linear Embedding', 'Isomap',
					'Laplacian Eigenmaps', 't-SNE' ):
				self.assertEqual( labels.count( label ), 1, str( labels ) )

			self.assertEqual( sum( button.key == f'{prefix}_tfidf_vectorizer_apply'
				for button in app.button ), 1 )
			self.assertEqual( sum( button.key == f'{prefix}_pca_apply' for button in app.button ), 1 )

			df_working = app.session_state[ 'df_working' ].copy( )
			app.multiselect( key=f'{prefix}_isomap_cols' ).set_value( embedded_columns )
			app.number_input( key=f'{prefix}_isomap_neighbors' ).set_value( len( df_working ) )
			app.button( key=f'{prefix}_isomap_apply' ).click( ).run( )
			self.assertFalse( app.exception, str( app.exception ) )
			self.assertTrue( any( 'Neighbors must be smaller' in error.value for error in app.error ) )
			pd.testing.assert_frame_equal( app.session_state[ 'df_working' ], df_working )
			app.number_input( key=f'{prefix}_isomap_neighbors' ).set_value( 5 )
			for method in ( 'lle', 'isomap', 'laplacian', 'tsne' ):
				with self.subTest( method=method ):
					key = f'{prefix}_{method}'
					app.multiselect( key=f'{key}_cols' ).set_value( embedded_columns )
					app.button( key=f'{key}_apply' ).click( ).run( )
					self.assertFalse( app.exception, str( app.exception ) )
					self.assertFalse( app.error, str( app.error ) )
					if prefix == 'classification':
						self.assertEqual( len( app.get( 'plotly_chart' ) ), 2 )
						scatter, _ = app.session_state[ 'classification_feature_charts' ][ 0 ]
						self.assertEqual( { trace.name for trace in scatter.data }, { 'A', 'B' } )
						self.assertEqual( len( { trace.marker.symbol for trace in scatter.data } ), 2 )
					df_result = (app.session_state[ 'df_processed' ] if prefix == 'classification' else
						app.session_state[ f'{prefix}_pipeline_engineered' ][ 0 ])
					if prefix != 'classification':
						self.assertTrue( app.session_state[ 'df_processed' ].empty )
						self.assertNotIn( '##### Processed Data', [ item.value for item in app.markdown ] )
					coordinates = [ f'{method}_1', f'{method}_2' ]
					self.assertEqual( list( df_result.columns ), [ 'Unselected', target ] + coordinates )
					pd.testing.assert_frame_equal( df_result[ [ 'Unselected', target ] ],
						df_working[ [ 'Unselected', target ] ] )
					self.assertEqual( app.session_state[ 'active_features' ],
						(coordinates + [ 'Unselected' ] if prefix == 'classification'
						 else [ 'Unselected' ] + coordinates) )

					if method == 'lle':
						if prefix == 'cluster':
							app.button( key='cluster_kmeans_run' ).click( ).run( )
							self.assertFalse( app.session_state[ 'df_cluster_kmeans_results' ].empty )
						else:
							app.checkbox( key=f'{prefix}_allow_exploratory_evaluation' ).check( ).run( )
							train_key = ( 'classification_logistic_train' if prefix == 'classification'
								else 'regression_ols_train' )
							app.button( key=train_key ).click( ).run( )
							self.assertIsNotNone( app.session_state[ 'model' ], str( app.error ) )
							self.assertEqual( app.session_state[ 'X_train' ].shape[ 1 ], 3 )
						self.assertFalse( app.exception, str( app.exception ) )
						self.assertFalse( app.error, str( app.error ) )

					app.button( key=f'{key}_reset' ).click( ).run( )
					self.assertFalse( app.exception, str( app.exception ) )
					if prefix == 'classification':
						pd.testing.assert_frame_equal( app.session_state[ 'df_processed' ], df_working )
					else:
						self.assertTrue( app.session_state[ 'df_processed' ].empty )
						self.assertIsNone( app.session_state[ f'{prefix}_pipeline_engineered' ] )
					pd.testing.assert_frame_equal( app.session_state[ 'df_working' ], df_working )
					self.assertEqual( app.session_state[ 'active_features' ], features )
					if prefix == 'classification':
						self.assertNotIn( 'classification_feature_charts', app.session_state )
					if method == 'lle':
						if prefix == 'cluster':
							self.assertNotIn( 'df_cluster_kmeans_results', app.session_state )
						else:
							self.assertIsNone( app.session_state[ 'model' ] )
