# state file generated using paraview version 5.13.1
import paraview
paraview.compatibility.major = 5
paraview.compatibility.minor = 13

#### import the simple module from the paraview
from paraview.simple import *
#### disable automatic camera reset on 'Show'
paraview.simple._DisableFirstRenderCameraReset()

# ----------------------------------------------------------------
# setup views used in the visualization
# ----------------------------------------------------------------

# get the material library
materialLibrary1 = GetMaterialLibrary()

# Create a new 'Render View'
renderView1 = CreateView('RenderView')
renderView1.ViewSize = [1346, 1103]
renderView1.AxesGrid = 'Grid Axes 3D Actor'
renderView1.Size = 212
renderView1.Location = 'Top Left'
renderView1.OrientationAxesVisibility = 0
renderView1.CenterOfRotation = [0.0, -1024.0, 774.0]
renderView1.StereoType = 'Crystal Eyes'
renderView1.CameraPosition = [1022.2534832121573, -1783.1815930424589, -918.3450347633083]
renderView1.CameraFocalPoint = [-273.02041799356925, 413.4346817110812, 527.4037147680912]
renderView1.CameraViewUp = [-0.26956936371333673, 0.41345750245137664, -0.8697041173950235]
renderView1.CameraFocalDisk = 1.0
renderView1.CameraParallelScale = 758.6995452746759
renderView1.LegendGrid = 'Legend Grid Actor'
renderView1.PolarGrid = 'Polar Grid Actor'
renderView1.BackEnd = 'OSPRay raycaster'
renderView1.OSPRayMaterialLibrary = materialLibrary1

# init the 'Grid Axes 3D Actor' selected for 'AxesGrid'
renderView1.AxesGrid.XTitle = '  X(m)  '
renderView1.AxesGrid.YTitle = '  Y(m)  '
renderView1.AxesGrid.ZTitle = '  Z(m)  '
renderView1.AxesGrid.XTitleColor = [0.0, 0.0, 0.0]
renderView1.AxesGrid.XTitleFontFamily = 'Times'
renderView1.AxesGrid.XTitleFontSize = 40
renderView1.AxesGrid.YTitleColor = [0.0, 0.0, 0.0]
renderView1.AxesGrid.YTitleFontFamily = 'Times'
renderView1.AxesGrid.YTitleFontSize = 40
renderView1.AxesGrid.ZTitleColor = [0.0, 0.0, 0.0]
renderView1.AxesGrid.ZTitleFontFamily = 'Times'
renderView1.AxesGrid.ZTitleFontSize = 40
renderView1.AxesGrid.ShowTicks = 0
renderView1.AxesGrid.LabelUniqueEdgesOnly = 0
renderView1.AxesGrid.XLabelColor = [0.0, 0.0, 0.0]
renderView1.AxesGrid.XLabelFontFamily = 'Times'
renderView1.AxesGrid.XLabelFontSize = 36
renderView1.AxesGrid.YLabelColor = [0.0, 0.0, 0.0]
renderView1.AxesGrid.YLabelFontFamily = 'Times'
renderView1.AxesGrid.YLabelFontSize = 36
renderView1.AxesGrid.ZLabelColor = [0.0, 0.0, 0.0]
renderView1.AxesGrid.ZLabelFontFamily = 'Times'
renderView1.AxesGrid.ZLabelFontSize = 36
renderView1.AxesGrid.XAxisUseCustomLabels = 1
renderView1.AxesGrid.XAxisLabels = [-500.0, -300.0, 0.0, 300.0, 500.0]
renderView1.AxesGrid.YAxisUseCustomLabels = 1
renderView1.AxesGrid.YAxisLabels = [-300.0, 0.0, 300.0, 500.0]
renderView1.AxesGrid.ZAxisUseCustomLabels = 1
renderView1.AxesGrid.ZAxisLabels = [500.0, 300.0, 250.0, 0.0]
renderView1.AxesGrid.DataBoundsScaleFactor = 1.0

SetActiveView(None)

# ----------------------------------------------------------------
# setup view layouts
# ----------------------------------------------------------------

# create new layout object 'Layout #1'
layout1 = CreateLayout(name='Layout #1')
layout1.AssignView(0, renderView1)
layout1.SetSize(1346, 1103)

# ----------------------------------------------------------------
# restore active view
SetActiveView(renderView1)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
# setup the data processing pipelines
# ----------------------------------------------------------------

# create a new 'Legacy VTK Reader'
morden_invvtk = LegacyVTKReader(registrationName='morden_inv.vtk', FileNames=['E:\\code_jintai\\VFEM\\tests\\outs\\AEM\\morden_inv.vtk'])

# create a new 'Clip'
plane_1 = Clip(registrationName='plane_1', Input=morden_invvtk)
plane_1.ClipType = 'Plane'
plane_1.HyperTreeGridClipper = 'Plane'
plane_1.Scalars = ['CELLS', 'cell_EC']
plane_1.Value = 6.0

# init the 'Plane' selected for 'ClipType'
plane_1.ClipType.Origin = [0.0, 0.0, 500.0]
plane_1.ClipType.Normal = [0.0, 0.0, 1.0]

# create a new 'Clip'
block_upper = Clip(registrationName='block_upper', Input=morden_invvtk)
block_upper.ClipType = 'Plane'
block_upper.HyperTreeGridClipper = 'Plane'
block_upper.Scalars = ['CELLS', 'cell_EC']
block_upper.Value = 6.0

# init the 'Plane' selected for 'ClipType'
block_upper.ClipType.Origin = [0.0, 0.0, 260.0]
block_upper.ClipType.Normal = [0.0, 0.0, -1.0]

# create a new 'Clip'
plane_2 = Clip(registrationName='plane_2', Input=plane_1)
plane_2.ClipType = 'Plane'
plane_2.HyperTreeGridClipper = 'Plane'
plane_2.Scalars = ['CELLS', 'cell_EC']
plane_2.Value = 6.0

# init the 'Plane' selected for 'ClipType'
plane_2.ClipType.Normal = [0.0, 0.0, -1.0]

# create a new 'Clip'
plane_3 = Clip(registrationName='plane_3', Input=plane_2)
plane_3.ClipType = 'Plane'
plane_3.HyperTreeGridClipper = 'Plane'
plane_3.Scalars = ['CELLS', 'cell_EC']
plane_3.Value = 6.0

# init the 'Plane' selected for 'ClipType'
plane_3.ClipType.Origin = [0.0, -500.0, 0.0]
plane_3.ClipType.Normal = [0.0, -1.0, 0.0]

# create a new 'Clip'
plane_4 = Clip(registrationName='plane_4', Input=plane_3)
plane_4.ClipType = 'Plane'
plane_4.HyperTreeGridClipper = 'Plane'
plane_4.Scalars = ['CELLS', 'cell_EC']
plane_4.Value = 6.0

# init the 'Plane' selected for 'ClipType'
plane_4.ClipType.Origin = [0.0, 500.0, 0.0]
plane_4.ClipType.Normal = [0.0, 1.0, 0.0]

# create a new 'Clip'
plane_5 = Clip(registrationName='plane_5', Input=plane_4)
plane_5.ClipType = 'Plane'
plane_5.HyperTreeGridClipper = 'Plane'
plane_5.Scalars = ['CELLS', 'cell_EC']
plane_5.Value = 6.0

# init the 'Plane' selected for 'ClipType'
plane_5.ClipType.Origin = [-500.0, 0.0, 0.0]
plane_5.ClipType.Normal = [-1.0, 0.0, 0.0]

# create a new 'Clip'
plane_6 = Clip(registrationName='plane_6', Input=plane_5)
plane_6.ClipType = 'Plane'
plane_6.HyperTreeGridClipper = 'Plane'
plane_6.Scalars = ['CELLS', 'cell_EC']
plane_6.Value = 6.0

# init the 'Plane' selected for 'ClipType'
plane_6.ClipType.Origin = [500.0, 0.0, 0.0]

# create a new 'Clip'
plane_7ub = Clip(registrationName='plane_7ub', Input=plane_6)
plane_7ub.ClipType = 'Plane'
plane_7ub.HyperTreeGridClipper = 'Plane'
plane_7ub.Scalars = ['CELLS', 'cell_EC']
plane_7ub.Value = 6.0

# init the 'Plane' selected for 'ClipType'
plane_7ub.ClipType.Normal = [0.0, 1.0, 0.0]

# create a new 'Clip'
plane_8_lb = Clip(registrationName='plane_8_lb', Input=plane_7ub)
plane_8_lb.ClipType = 'Plane'
plane_8_lb.HyperTreeGridClipper = 'Plane'
plane_8_lb.Scalars = ['CELLS', 'cell_EC']
plane_8_lb.Value = 6.0

# init the 'Plane' selected for 'ClipType'
plane_8_lb.ClipType.Origin = [0.0, -250.0, -250.0]
plane_8_lb.ClipType.Normal = [-1.0, 0.0, 0.0]

# create a new 'Clip'
plane_7_ub_bot = Clip(registrationName='plane_7_ub_bot', Input=plane_7ub)
plane_7_ub_bot.ClipType = 'Plane'
plane_7_ub_bot.HyperTreeGridClipper = 'Plane'
plane_7_ub_bot.Scalars = ['CELLS', 'cell_EC']
plane_7_ub_bot.Value = 6.0

# init the 'Plane' selected for 'ClipType'
plane_7_ub_bot.ClipType.Origin = [0.0, 0.0, 400.0]
plane_7_ub_bot.ClipType.Normal = [0.0, 0.0, -1.0]

# create a new 'Clip'
plane_7_ub_bot_1 = Clip(registrationName='plane_7_ub_bot', Input=plane_7_ub_bot)
plane_7_ub_bot_1.ClipType = 'Plane'
plane_7_ub_bot_1.HyperTreeGridClipper = 'Plane'
plane_7_ub_bot_1.Scalars = ['CELLS', 'cell_EC']
plane_7_ub_bot_1.Value = 6.0

# init the 'Plane' selected for 'ClipType'
plane_7_ub_bot_1.ClipType.Origin = [0.0, -300.0, 0.0]
plane_7_ub_bot_1.ClipType.Normal = [0.0, -1.0, 0.0]

# create a new 'Calculator'
bottom_Block_calculator = Calculator(registrationName='bottom_Block_calculator', Input=plane_7_ub_bot_1)
bottom_Block_calculator.AttributeType = 'Cell Data'
bottom_Block_calculator.Function = 'log10(cell_EC)'

# create a new 'Clip'
block_lower = Clip(registrationName='block_lower', Input=block_upper)
block_lower.ClipType = 'Plane'
block_lower.HyperTreeGridClipper = 'Plane'
block_lower.Scalars = ['CELLS', 'cell_EC']
block_lower.Value = 6.0

# init the 'Plane' selected for 'ClipType'
block_lower.ClipType.Origin = [0.0, 0.0, 300.0]
block_lower.ClipType.Normal = [0.0, 0.0, 1.0]

# create a new 'Clip'
block_left = Clip(registrationName='block_left', Input=block_lower)
block_left.ClipType = 'Plane'
block_left.HyperTreeGridClipper = 'Plane'
block_left.Scalars = ['CELLS', 'cell_EC']
block_left.Value = 6.0

# init the 'Plane' selected for 'ClipType'
block_left.ClipType.Origin = [-300.0, 0.0, 0.0]
block_left.ClipType.Normal = [-1.0, 0.0, 0.0]

# create a new 'Clip'
block_right = Clip(registrationName='block_right', Input=block_left)
block_right.ClipType = 'Plane'
block_right.HyperTreeGridClipper = 'Plane'
block_right.Scalars = ['CELLS', 'cell_EC']
block_right.Value = 6.0

# init the 'Plane' selected for 'ClipType'
block_right.ClipType.Origin = [300.0, 0.0, 0.0]

# create a new 'Clip'
block_front = Clip(registrationName='block_front', Input=block_right)
block_front.ClipType = 'Plane'
block_front.HyperTreeGridClipper = 'Plane'
block_front.Scalars = ['CELLS', 'cell_EC']
block_front.Value = 6.0

# init the 'Plane' selected for 'ClipType'
block_front.ClipType.Origin = [0.0, 100.0, 0.0]
block_front.ClipType.Normal = [0.0, 1.0, 0.0]

# create a new 'Clip'
block_back = Clip(registrationName='block_back', Input=block_front)
block_back.ClipType = 'Plane'
block_back.HyperTreeGridClipper = 'Plane'
block_back.Scalars = ['CELLS', 'cell_EC']
block_back.Value = 6.0

# init the 'Plane' selected for 'ClipType'
block_back.ClipType.Origin = [0.0, -90.0, 0.0]
block_back.ClipType.Normal = [0.0, -1.0, 0.0]

# create a new 'Calculator'
anmaliesBlock = Calculator(registrationName='anmaliesBlock', Input=block_back)
anmaliesBlock.AttributeType = 'Cell Data'
anmaliesBlock.Function = 'log10(cell_EC)'

# create a new 'Clip'
plane_7lb = Clip(registrationName='plane_7lb', Input=plane_6)
plane_7lb.ClipType = 'Plane'
plane_7lb.HyperTreeGridClipper = 'Plane'
plane_7lb.Scalars = ['CELLS', 'cell_EC']
plane_7lb.Value = 6.0

# init the 'Plane' selected for 'ClipType'
plane_7lb.ClipType.Normal = [0.0, -1.0, 0.0]

# create a new 'Calculator'
background_Block_calculator = Calculator(registrationName='background_Block_calculator', Input=plane_7lb)
background_Block_calculator.AttributeType = 'Cell Data'
background_Block_calculator.Function = 'log10(cell_EC)'

# ----------------------------------------------------------------
# setup the visualization in view 'renderView1'
# ----------------------------------------------------------------

# show data from anmaliesBlock
anmaliesBlockDisplay = Show(anmaliesBlock, renderView1, 'UnstructuredGridRepresentation')

# get 2D transfer function for 'Result'
resultTF2D = GetTransferFunction2D('Result')

# get color transfer function/color map for 'Result'
resultLUT = GetColorTransferFunction('Result')
resultLUT.TransferFunction2D = resultTF2D
resultLUT.RGBPoints = [-2.3010299956639813, 0.231373, 0.298039, 0.752941, -2.0, 0.865003, 0.865003, 0.865003, -1.0, 0.705882, 0.0156863, 0.14902]
resultLUT.ScalarRangeInitialized = 1.0

# get opacity transfer function/opacity map for 'Result'
resultPWF = GetOpacityTransferFunction('Result')
resultPWF.Points = [-2.3010299956639813, 0.0, 0.5, 0.0, -1.0, 1.0, 0.5, 0.0]
resultPWF.ScalarRangeInitialized = 1

# trace defaults for the display properties.
anmaliesBlockDisplay.Representation = 'Surface With Edges'
anmaliesBlockDisplay.ColorArrayName = ['CELLS', 'Result']
anmaliesBlockDisplay.LookupTable = resultLUT
anmaliesBlockDisplay.SelectNormalArray = 'None'
anmaliesBlockDisplay.SelectTangentArray = 'None'
anmaliesBlockDisplay.SelectTCoordArray = 'None'
anmaliesBlockDisplay.TextureTransform = 'Transform2'
anmaliesBlockDisplay.OSPRayScaleFunction = 'Piecewise Function'
anmaliesBlockDisplay.Assembly = ''
anmaliesBlockDisplay.SelectedBlockSelectors = ['']
anmaliesBlockDisplay.SelectOrientationVectors = 'None'
anmaliesBlockDisplay.ScaleFactor = 60.0
anmaliesBlockDisplay.SelectScaleArray = 'Result'
anmaliesBlockDisplay.GlyphType = 'Arrow'
anmaliesBlockDisplay.GlyphTableIndexArray = 'Result'
anmaliesBlockDisplay.GaussianRadius = 3.0
anmaliesBlockDisplay.SetScaleArray = ['POINTS', '']
anmaliesBlockDisplay.ScaleTransferFunction = 'Piecewise Function'
anmaliesBlockDisplay.OpacityArray = ['POINTS', '']
anmaliesBlockDisplay.OpacityTransferFunction = 'Piecewise Function'
anmaliesBlockDisplay.DataAxesGrid = 'Grid Axes Representation'
anmaliesBlockDisplay.PolarAxes = 'Polar Axes Representation'
anmaliesBlockDisplay.ScalarOpacityFunction = resultPWF
anmaliesBlockDisplay.ScalarOpacityUnitDistance = 55.31315034299775
anmaliesBlockDisplay.OpacityArrayName = ['CELLS', 'Result']
anmaliesBlockDisplay.SelectInputVectors = ['POINTS', '']
anmaliesBlockDisplay.WriteLog = ''

# show data from background_Block_calculator
background_Block_calculatorDisplay = Show(background_Block_calculator, renderView1, 'UnstructuredGridRepresentation')

# trace defaults for the display properties.
background_Block_calculatorDisplay.Representation = 'Surface With Edges'
background_Block_calculatorDisplay.ColorArrayName = ['CELLS', 'Result']
background_Block_calculatorDisplay.LookupTable = resultLUT
background_Block_calculatorDisplay.SelectNormalArray = 'None'
background_Block_calculatorDisplay.SelectTangentArray = 'None'
background_Block_calculatorDisplay.SelectTCoordArray = 'None'
background_Block_calculatorDisplay.TextureTransform = 'Transform2'
background_Block_calculatorDisplay.OSPRayScaleFunction = 'Piecewise Function'
background_Block_calculatorDisplay.Assembly = ''
background_Block_calculatorDisplay.SelectedBlockSelectors = ['']
background_Block_calculatorDisplay.SelectOrientationVectors = 'None'
background_Block_calculatorDisplay.ScaleFactor = 60.0
background_Block_calculatorDisplay.SelectScaleArray = 'Result'
background_Block_calculatorDisplay.GlyphType = 'Arrow'
background_Block_calculatorDisplay.GlyphTableIndexArray = 'Result'
background_Block_calculatorDisplay.GaussianRadius = 3.0
background_Block_calculatorDisplay.SetScaleArray = ['POINTS', '']
background_Block_calculatorDisplay.ScaleTransferFunction = 'Piecewise Function'
background_Block_calculatorDisplay.OpacityArray = ['POINTS', '']
background_Block_calculatorDisplay.OpacityTransferFunction = 'Piecewise Function'
background_Block_calculatorDisplay.DataAxesGrid = 'Grid Axes Representation'
background_Block_calculatorDisplay.PolarAxes = 'Polar Axes Representation'
background_Block_calculatorDisplay.ScalarOpacityFunction = resultPWF
background_Block_calculatorDisplay.ScalarOpacityUnitDistance = 55.31315034299775
background_Block_calculatorDisplay.OpacityArrayName = ['CELLS', 'Result']
background_Block_calculatorDisplay.SelectInputVectors = ['POINTS', '']
background_Block_calculatorDisplay.WriteLog = ''

# show data from bottom_Block_calculator
bottom_Block_calculatorDisplay = Show(bottom_Block_calculator, renderView1, 'UnstructuredGridRepresentation')

# trace defaults for the display properties.
bottom_Block_calculatorDisplay.Representation = 'Surface With Edges'
bottom_Block_calculatorDisplay.ColorArrayName = ['CELLS', 'Result']
bottom_Block_calculatorDisplay.LookupTable = resultLUT
bottom_Block_calculatorDisplay.SelectNormalArray = 'None'
bottom_Block_calculatorDisplay.SelectTangentArray = 'None'
bottom_Block_calculatorDisplay.SelectTCoordArray = 'None'
bottom_Block_calculatorDisplay.TextureTransform = 'Transform2'
bottom_Block_calculatorDisplay.OSPRayScaleFunction = 'Piecewise Function'
bottom_Block_calculatorDisplay.Assembly = ''
bottom_Block_calculatorDisplay.SelectedBlockSelectors = ['']
bottom_Block_calculatorDisplay.SelectOrientationVectors = 'None'
bottom_Block_calculatorDisplay.ScaleFactor = 60.0
bottom_Block_calculatorDisplay.SelectScaleArray = 'Result'
bottom_Block_calculatorDisplay.GlyphType = 'Arrow'
bottom_Block_calculatorDisplay.GlyphTableIndexArray = 'Result'
bottom_Block_calculatorDisplay.GaussianRadius = 3.0
bottom_Block_calculatorDisplay.SetScaleArray = ['POINTS', '']
bottom_Block_calculatorDisplay.ScaleTransferFunction = 'Piecewise Function'
bottom_Block_calculatorDisplay.OpacityArray = ['POINTS', '']
bottom_Block_calculatorDisplay.OpacityTransferFunction = 'Piecewise Function'
bottom_Block_calculatorDisplay.DataAxesGrid = 'Grid Axes Representation'
bottom_Block_calculatorDisplay.PolarAxes = 'Polar Axes Representation'
bottom_Block_calculatorDisplay.ScalarOpacityFunction = resultPWF
bottom_Block_calculatorDisplay.ScalarOpacityUnitDistance = 55.31315034299775
bottom_Block_calculatorDisplay.OpacityArrayName = ['CELLS', 'Result']
bottom_Block_calculatorDisplay.SelectInputVectors = ['POINTS', '']
bottom_Block_calculatorDisplay.WriteLog = ''

# setup the color legend parameters for each legend in this view

# get color legend/bar for resultLUT in view renderView1
resultLUTColorBar = GetScalarBar(resultLUT, renderView1)
resultLUTColorBar.WindowLocation = 'Any Location'
resultLUTColorBar.Position = [0.7912332838038633, 0.4904805077062556]
resultLUTColorBar.Title = 'lg($\\sigma$)'
resultLUTColorBar.ComponentTitle = ''
resultLUTColorBar.HorizontalTitle = 1
resultLUTColorBar.TitleColor = [0.0, 0.0, 0.0]
resultLUTColorBar.TitleFontFamily = 'Times'
resultLUTColorBar.TitleFontSize = 40
resultLUTColorBar.LabelColor = [0.0, 0.0, 0.0]
resultLUTColorBar.LabelFontFamily = 'Times'
resultLUTColorBar.LabelFontSize = 40
resultLUTColorBar.ScalarBarThickness = 30
resultLUTColorBar.ScalarBarLength = 0.3300000000000006
resultLUTColorBar.RangeLabelFormat = '%-#3.1f'

# set color bar visibility
resultLUTColorBar.Visibility = 1

# show color legend
anmaliesBlockDisplay.SetScalarBarVisibility(renderView1, True)

# show color legend
background_Block_calculatorDisplay.SetScalarBarVisibility(renderView1, True)

# show color legend
bottom_Block_calculatorDisplay.SetScalarBarVisibility(renderView1, True)

# ----------------------------------------------------------------
# setup color maps and opacity maps used in the visualization
# note: the Get..() functions create a new object, if needed
# ----------------------------------------------------------------

# ----------------------------------------------------------------
# setup animation scene, tracks and keyframes
# note: the Get..() functions create a new object, if needed
# ----------------------------------------------------------------

# get time animation track
timeAnimationCue1 = GetTimeTrack()

# initialize the animation scene

# get the time-keeper
timeKeeper1 = GetTimeKeeper()

# initialize the timekeeper

# initialize the animation track

# get animation scene
animationScene1 = GetAnimationScene()

# initialize the animation scene
animationScene1.ViewModules = renderView1
animationScene1.Cues = timeAnimationCue1
animationScene1.AnimationTime = 0.0

# ----------------------------------------------------------------
# restore active source
SetActiveSource(anmaliesBlock)
# ----------------------------------------------------------------


##--------------------------------------------
## You may need to add some code at the end of this python script depending on your usage, eg:
#
## Render all views to see them appears
# RenderAllViews()
#
## Interact with the view, usefull when running from pvpython
# Interact()
#
## Save a screenshot of the active view
# SaveScreenshot("path/to/screenshot.png")
#
## Save a screenshot of a layout (multiple splitted view)
# SaveScreenshot("path/to/screenshot.png", GetLayout())
#
## Save all "Extractors" from the pipeline browser
# SaveExtracts()
#
## Save a animation of the current active view
# SaveAnimation()
#
## Please refer to the documentation of paraview.simple
## https://www.paraview.org/paraview-docs/latest/python/paraview.simple.html
##--------------------------------------------